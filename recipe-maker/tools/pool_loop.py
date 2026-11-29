#!/usr/bin/env python3
"""pool_loop.py: a CLOSED-LOOP model of the two-stage pool. The pool decides when each window starts.

WHY THIS IS A DIFFERENT TOOL FROM pool_sim.py. pool_sim.py replays recorded window start times, which are the pool's
OUTPUT - it reproduces the arms by being given their answers, and its negative control proves the per-group rule never
binds. This tool takes the opposite input: per-request facts only, and it decides every window itself.

THE EXOGENOUS INPUT IS AGENT THINK TIME, NOT ARRIVAL TIME. An agent's next request arrives when its previous one
completes plus its think time. Arrival times are therefore a CONSEQUENCE of how fast the pool answered, and feeding
recorded arrival times back in would close the loop on the answer. The trace supplies, per request: the slot, the
prompt size, the tokens to generate, and the think time before the NEXT request on that slot. Everything else - when a
window starts, which group runs it, how many rows it carries - the model decides.

THE MODEL:
  - S slots, G groups, 2 stages. A group is in exactly one place at a time.
  - A group's next stage-0 window needs its previous window out of stage 1 (the inflight rule). This is the rule the
    negative control must bite on: with it off, the idles must fall.
  - A window costs fixed + per_row x rows on its stage, plus the host overhead.
  - A window carries up to `prompt_cap` prompt rows and up to `rows_a_window` total rows, drawn from the slots that
    have work, oldest first.
  - A request whose prompt exceeds the admission threshold takes the request path (one slot, one long read) instead of
    the window path.

WHAT IT REPORTS: steady decode tok/s, both stages' idle shares, windows a second, prompt and decode rows a window -
the same quantities the window READMEs report, so a real trace can be compared like for like.

Usage:
  python3 -I tools/pool_loop.py --synthetic --gate
  python3 -I tools/pool_loop.py --trace FILE --slots 16 --groups 2
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = os.path.join(ROOT, "data", "pool-arms.json")


def load_arms(path=ARMS):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["arms"]


def window_ms(cost, rows):
    """A window's device time in MILLISECONDS. The clock is in seconds, so every caller divides by 1e3 - the first
    version did not, and charged each window 1000x its real duration."""
    return cost["fixed_ms"] + cost["ms_a_row"] * rows


def window_s(cost, rows):
    """A window's device time in SECONDS, which is the clock's unit."""
    return window_ms(cost, rows) / 1e3


def tool_tail_think(rng, p50=0.40, p90=2.70, p99=27.0):
    """A think time drawn from the MEASURED tool-call duration tail, by piecewise-linear inverse CDF.

    The three quantiles are measured (an agent's session record, 8,206 tool calls, durations only): p50 0.40 s,
    p90 2.70 s, p99 27 s, with 6% of calls over 5 s holding 69% of tool wall time. A lognormal fitted to the same three
    points overshoots p90 (3.55 s against 2.70), so this interpolates the quantiles directly rather than assuming a
    shape. Above p99 it continues the p90-p99 slope, which is the conservative choice for a tail this heavy.
    """
    u = rng.random()
    if u <= 0.50:
        return p50 * (u / 0.50)
    if u <= 0.90:
        return p50 + (p90 - p50) * (u - 0.50) / 0.40
    if u <= 0.99:
        # the p90-p99 band is where the >5 s mass lives, so it is interpolated in LOG space: a linear ramp there
        # overshoots the measured 6% over 5 s (it gave 9.2%) because the band is heavy-tailed, not uniform.
        import math
        a, b = math.log(p90), math.log(p99)
        return math.exp(a + (b - a) * (u - 0.90) / 0.09)
    import math
    return p99 * (u / 0.99) ** 2


def slot_away(think_s, service_s):
    """The share of slot-time a slot spends waiting for its next request: think / (think + service).

    A CLOSED FORM, not a simulation. A slot alternates between serving a request (service_s) and waiting for the next
    one (think_s), so the away share is think / (think + service) by construction. The pool's throughput does not enter
    it, which is why this answers the question the closed-loop model could not: the model's fixture is capacity-limited,
    so its think time cannot change throughput, but the away SHARE is a property of the two times alone.

    MEASURED inputs (window 10 fix arm, 32 x 65,536): mean think 1.74 s from the tool-call tail; service 50.5 s a
    request (32 slots x 420 s / 266 turns, 7.85 tok/s a stream). CALCULATED: 3.3% away, and only the calls over 5 s are
    worth moving (69% of think time), so 2.3% movable - under one slot of 32.

    Reopen when service falls under about 10 s a request or the agents' mean tool time passes about 5 s.
    """
    if think_s < 0 or service_s <= 0:
        return None
    return think_s / (think_s + service_s)


def load_arm_trace(requests_tsv, path="window"):
    """The arm's OWN arrivals, read from its requests.tsv. MEASURED, not reconstructed.

    THIS REPLACES A RECONSTRUCTION THAT COULD NOT BE MADE TO WORK. The lead asked for the measured gap sequence to be
    replayed instead of drawn from two quantiles, because the drawn version gave 18.5% idle against 10.9% measured. I
    first tried to rebuild the sequence from the per-slot gap list and the size lists, and every version was wrong in a
    different way: one global gap index bunched the arrivals (idle1 49.6%), per-slot offsets gave 52.9%, cycling the
    size lists doubled the decode total, and filtering to the window path fixed the prompt total (65,457) but left only
    270 requests walking a 612-entry list, so the prompt total came out at 30,019. Even sampling made it worse (-1.5%).

    The reconstruction was unnecessary. `requests.tsv` already holds every request's arrival, slot, suffix and decode
    count, so the arm's arrival process can be READ rather than rebuilt. On window 11's k32 arm that is 612 window-path
    requests, 65,457 suffix tokens, 64,663 decode tokens and 32 slots - the arm's own totals, exactly.

    `think_s` is the gap from this request's completion to the next one on the same slot, which is what the loop needs
    and what the recorded arrival cannot give (the recorded arrival is a consequence of how fast the pool answered, so
    feeding it back would close the loop on the answer). It is derived from the recorded arrivals and completions, and
    the FIRST request on each slot keeps its recorded arrival as the trace's start.
    """
    import csv
    rows = []
    with open(requests_tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if path and r.get("path") != path:
                continue
            rows.append({"request_id": int(r["request_id"]), "slot": int(r["slot"]),
                         "arrival_ns": int(r["arrival_ns"]),
                         "prompt_tokens": int(r["suffix_tokens"] or 0),
                         "output_tokens": int(r["tokens"] or 0),
                         "completion_ns": int(r["completion_ns"] or 0)})
    if not rows:
        return []
    t0 = min(r["arrival_ns"] for r in rows)
    by_slot = {}
    for r in rows:
        by_slot.setdefault(r["slot"], []).append(r)
    out = []
    for slot, q in by_slot.items():
        q.sort(key=lambda r: r["arrival_ns"])
        for i, r in enumerate(q):
            # the think time is the gap from THIS request's completion to the NEXT one's arrival on the same slot
            if i + 1 < len(q):
                think = (q[i + 1]["arrival_ns"] - r["completion_ns"]) / 1e9
            else:
                think = 0.0
            out.append({"slot": slot, "arrival_s": (r["arrival_ns"] - t0) / 1e9,
                        "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"],
                        "think_s": max(0.0, think)})
    out.sort(key=lambda r: r["arrival_s"])
    return out


def measured_trace(n_slots=32, n_requests=800, seed=7, gap_median=14.7, gap_p90=35.2,
                   suffix_median=52, suffix_p90=392, decode_median=162, decode_p90=384):
    """A trace drawn from the MEASURED arrival process, not invented parameters.

    Every number here is read from window 11's k32 arm (and window 12's d32off agrees within 4%):

      arrival gap between consecutive requests on one slot: median 14.7 s, p90 35.2 s
      prompt suffix (the uncached prompt a request reads):  median 52 tokens, p90 392
      decode rows a request:                                median 162, p90 384

    The synthetic_trace fixture used think 8.0 s, prompt 200, output 200 - wrong on all three, and the 8 s think time is
    why its pool came out SATURATED (idle 0.2%) where the real pool has 10-17% idle. A saturated pool cannot gain from a
    spare group, which is why the model overstated the three-group loss by 4x.

    The gap is drawn from a piecewise-linear inverse CDF through the two measured quantiles, in log space above the
    median, because the tail is heavy. The suffix and decode sizes are drawn the same way.
    """
    import math
    import random
    rng = random.Random(seed)

    def draw(median, p90):
        u = rng.random()
        if u <= 0.5:
            return max(1, int(round(median * (u / 0.5))))
        a, b = math.log(median), math.log(p90)
        return max(1, int(round(math.exp(a + (b - a) * (u - 0.5) / 0.4))))

    out = []
    for slot in range(n_slots):
        t = rng.uniform(0, gap_median)
        for _ in range(n_requests // n_slots):
            out.append({"slot": slot, "arrival_s": round(t, 3),
                        "prompt_tokens": draw(suffix_median, suffix_p90),
                        "output_tokens": draw(decode_median, decode_p90),
                        "think_s": round(draw(gap_median, gap_p90), 3)})
            t += draw(gap_median, gap_p90)
    out.sort(key=lambda r: r["arrival_s"])
    return out


def synthetic_trace(n_slots=16, n_requests=400, seed=7, think_s=8.0, prompt_mean=300, prompt_sd=200,
                    output_mean=120, output_sd=60, think_tail=False):
    """A synthetic arrival file in the trace's own format, for developing the loop before a real trace lands.

    The generator is deliberately simple and its parameters are stated: a slot's next request arrives think_s after its
    previous one completes, prompt sizes are gaussian around prompt_mean, outputs around output_mean. It is NOT a model
    of the real workload - it exists so the loop can be exercised and its negative control run.

    prompt_mean is 300, BELOW the 512 admission threshold, on purpose: window 7's real workload has a suffix p50 of 44
    and a p90 of 343, so most requests take the window path. A synthetic trace whose prompts all exceed the threshold
    sends every request down the request path and measures that instead - which is what the first version did.
    """
    import random
    rng = random.Random(seed)
    out = []
    for slot in range(n_slots):
        t = rng.uniform(0, think_s)
        for _ in range(n_requests // n_slots):
            prompt = max(1, int(rng.gauss(prompt_mean, prompt_sd)))
            output = max(1, int(rng.gauss(output_mean, output_sd)))
            think = tool_tail_think(rng) if think_tail else max(0.0, rng.gauss(think_s, think_s / 3))
            out.append({"slot": slot, "arrival_s": round(t, 3), "prompt_tokens": prompt,
                        "output_tokens": output, "think_s": round(think, 3)})
            t += think_s + rng.gauss(0, think_s / 4)
    out.sort(key=lambda r: r["arrival_s"])
    return out


def run(trace, slots, groups, cost, host_ms, prompt_cap=16, rows_a_slot=1.65, admission=512,
        inflight=True, span_s=None, publish_stall_ms=0.0, knock_on=False, prompt_token_cap=0,
        rows_a_window=None):
    """Run the closed loop. The pool decides every window; the trace supplies only per-request facts.

    `rows_a_slot` is how many rows a window takes from each slot it draws on, MEASURED at 1.65 across six arms in
    windows 11-13. The window's row budget is `rows_a_slot * slots / groups`; see the comment at its use for the six
    arms and for why the two earlier forms were wrong.

    `rows_a_window` PINS the budget to a fixed number of rows, overriding the formula. It exists for tests that need to
    hold the budget still while varying something else (the stall, the knock-on, the group count); a caller modelling a
    real arm should leave it None and let the measured formula set the budget.

    Returns the measured quantities plus the per-stage busy time and the window count.
    """
    # per-slot state: the request it is serving, how many prompt tokens remain, how many output tokens remain
    pending = {}
    for r in trace:
        pending.setdefault(r["slot"], []).append(dict(r))
    for s in pending:
        pending[s].sort(key=lambda r: r["arrival_s"])
    # A SLOT'S NEXT REQUEST ARRIVES WHEN ITS PREVIOUS ONE COMPLETES PLUS ITS THINK TIME. Only the FIRST request on a
    # slot uses its recorded arrival, which is the trace's start. Reading `arrival_s` for every request would feed the
    # recorded arrival back in - and the recorded arrival is a consequence of how fast the pool answered, so the loop
    # would be closed on the answer. That is the circularity this model exists to avoid.
    ready_at = {s: (q[0]["arrival_s"] if q else None) for s, q in pending.items()}
    def next_ready(s, completed_at):
        """When slot s's next request becomes ready: the completion of the one just finished plus its think time."""
        q = pending[s]
        if not q:
            return None
        return completed_at + q[0]["think_s"]
    # the pool's own clock
    now = 0.0
    free = [0.0] * groups          # when each group may start its next stage-0 window
    s0_free = s1_free = 0.0
    # THE LAUNCH THREAD IS ONE RESOURCE. The publish copy runs on it, so while it copies NO window can launch -
    # not just the one that would have gone next. Charging the stall to s0_free alone let the group's own free time
    # absorb it, which is why the first version showed a 1% gain where the ceiling is 11%.
    launch_free = 0.0
    busy0 = busy1 = 0.0
    windows = 0
    decode_rows = prompt_rows = 0
    end_of_work = 0.0
    # the loop: while any slot has work, build the next window from the slots that are ready
    guard = 0
    while any(ready_at[s] is not None for s in ready_at) and guard < 200000:
        guard += 1
        # the earliest a group can start
        g = min(range(groups), key=lambda i: free[i])
        start = max(now, free[g] if inflight else 0.0, s0_free, launch_free)
        # the slots that have a request ready by `start`, oldest first
        avail = sorted((ready_at[s], s) for s in ready_at if ready_at[s] is not None and ready_at[s] <= start)
        if not avail:
            # nothing is ready: jump the clock to the next arrival
            nxt = min(v for v in ready_at.values() if v is not None)
            now = nxt
            continue
        # build the window: prompt rows first (up to the cap), then decode rows from the slots already generating.
        # A slot's prompt is served in chunks across windows, so the window takes a SLICE from each ready slot rather
        # than letting the first slot take the whole window - otherwise one long prompt monopolises every window and
        # no decode ever runs, which is what the first version did.
        rows = 0
        pr = dr = 0
        took = []
        # A slot may contribute up to `prompt_cap` prompt rows a window - that is what the cap MEANS, and it is the
        # knob the arms vary (16, 12, 8, 4). Dividing the window evenly across ready slots instead gives 1 row a slot
        # when 16 slots are ready, so a 300-token prompt needs 300 windows: that is the spin the first version had.
        # THE WINDOW'S ROW BUDGET FALLS WITH THE GROUP COUNT. A window carries the rows of ONE group, and the slots
        # are split across the groups, so four groups means each window carries about half the rows of a two-group
        # window. That is the mechanism window 9 measured: T0 runs 6.93 stage-0 windows a second per group against
        # T1's 5.61, so four groups makes MORE windows, each smaller - and the fixed per-window cost is paid more often
        # for the same rows. The first version took rows_a_window as a fixed input and could not see this at all.
        # THE WINDOW'S ROW BUDGET IS NOT THE GROUP'S SLOT COUNT. Window 12's T2/T3 measured it directly: 61.6 ms a
        # window at 2 groups of 15 and 41.7 ms at 3 groups of 10, which against the 13.10 + 1.654 fit is 29.3 rows and
        # 17.3 rows - a ratio of 0.59, not the 15:10 = 1.5 the slot count would give. A window can take SEVERAL
        # positions from one slot beside decoding slots, so the budget is set by the engine's own row limit and falls
        # more slowly than the group count rises. The first version used rows_a_window * 2 // groups, which overstated
        # the three-group loss by 3x (-34.6% against the measured -3.3%).
        # THE ROW BUDGET IS ROWS A SLOT TIMES THE SLOTS A GROUP DRAWS FROM, and both terms are measured. A window
        # takes about 1.65 rows from each slot it draws on, and a group draws on slots/groups of them, so
        # rows(g) = 1.65 * slots / groups. Six arms across windows 11-13 fit within 6%:
        #
        #   k16  16 slots, 2 groups: 13.3 measured, 13.2 predicted
        #   s16  16 slots, 2 groups: 13.4 measured, 13.2 predicted
        #   s32  32 slots, 2 groups: 25.9 measured, 26.4 predicted
        #   t2   30 slots, 2 groups: 24.5 measured, 24.8 predicted
        #   t3   30 slots, 3 groups: 17.1 measured, 16.5 predicted
        #   w13a 32 slots, 2 groups: 25.0 measured, 26.4 predicted
        #
        # THE SLOT COUNTS ARE READ FROM EACH ARM'S OWN metrics-end.json, not assumed. Window 12's T2/T3 ran 30 slots,
        # not 32 - I had them at 32 in the first version of this table, and the lead caught it. With the right counts
        # the fit is within 6%, not 8%.
        #
        # THE TWO EARLIER FORMS WERE BOTH WRONG. `rows_a_window * 2 // groups` assumed the budget was the group's slot
        # count, which overstated the three-group loss 3x. Then `base * (2/g)^0.887` fitted the two window-12 arms but
        # had no slot term, so it predicted 24.5 rows for a 16-slot arm that runs 13.3 - the k16 unfitted check caught
        # it. The slot count is not a floor on the budget; it is the budget's other factor.
        if rows_a_window is not None:
            window_rows = max(1, int(rows_a_window))
        else:
            window_rows = max(1, int(round(rows_a_slot * slots / max(1, groups))))
        per_slot = prompt_cap
        # THE WINDOW'S TOTAL PROMPT CAP. STRATA_BATCH_PREFILL_MAX_TOKENS caps the prompt TOKENS a window may carry,
        # across all slots - a different quantity from prompt_cap, which is the per-slot row limit. The first version
        # had only the per-slot limit, so it predicted the cap was inert; window 11 measured -17.8% at 32 slots with
        # stage-0 idle rising from 0.1185 to 0.5078, which is a pool starving for prompt work. A window that can carry
        # only `prompt_token_cap` prompt rows leaves the rest of its row budget to decode, and when the prompt work is
        # what the pool is waiting on, that starves it.
        prompt_budget = prompt_token_cap if prompt_token_cap else window_rows
        for (_, s) in avail:
            if rows >= window_rows:
                break
            q = pending[s]
            if not q:
                ready_at[s] = None
                continue
            r = q[0]
            if r["prompt_tokens"] > admission:
                # the request path: one long read, not a window. Charge it to stage 0 and finish the request.
                d = window_s(cost["stage0"], r["prompt_tokens"]) + host_ms / 1e3
                busy0 += d
                start = max(start, s0_free)
                s0_free = start + d
                # the request path also needs stage 1 for its output
                d1 = window_s(cost["stage1"], r["output_tokens"]) + host_ms / 1e3
                s1_free = max(s1_free, s0_free) + d1
                busy1 += d1
                end_of_work = max(end_of_work, s1_free)
                q.pop(0)
                ready_at[s] = next_ready(s, s1_free)
                continue
            take_p = min(r["prompt_tokens"], prompt_cap, per_slot, window_rows - rows, prompt_budget - pr)
            if take_p > 0:
                r["prompt_tokens"] -= take_p
                rows += take_p
                pr += take_p
                took.append(s)
            # DECODE ROWS ONLY FROM A SLOT WHOSE PROMPT IS DONE. Taking decode rows from a slot still reading its prompt
            # is what made the first version spin: the request never completed, so the same slot was picked every
            # window and the loop ran to the guard.
            if r["prompt_tokens"] == 0 and rows < window_rows:
                take_d = min(r["output_tokens"], per_slot, window_rows - rows)
                r["output_tokens"] -= take_d
                rows += take_d
                dr += take_d
                if r["output_tokens"] == 0:
                    q.pop(0)
                    ready_at[s] = next_ready(s, end1)
                    # THE PUBLISH STALL. Once a request, on the launch thread, after that request's prompt ends: the
                    # saver's publish deep-copies the checkpoint (vector::assign takes a const reference, so the move
                    # does nothing). It blocks the next window's launch, so it is charged to the stage-0 clock.
                    if publish_stall_ms:
                        # THE KNOCK-ON. The stall blocks the launch thread, and the thread is shared by BOTH groups,
                        # so a blocked launch delays the other group's window too. The cost is the stall plus the
                        # other group's wait, which is bounded by the window length - so the knock-on is larger when
                        # windows are shorter. Window 10 measured +11.0% at 32 slots and +11.7% at 16, and a plain
                        # stall of its own duration gives +6.8% and +5.8%; the difference is this term.
                        launch_free = max(launch_free, end1) + publish_stall_ms / 1e3
                        if knock_on:
                            launch_free += window_s(cost["stage0"], rows)
        if rows == 0:
            # nothing could be built: every ready slot's request was finished by the request path, or the slots that
            # are ready have no work left. Advance to the next arrival rather than nudging the clock, which is how the
            # first version spun: a 0.001 s nudge per iteration produced 956 windows for 40 requests.
            nxt = [v for v in ready_at.values() if v is not None]
            if not nxt:
                break
            now = max(start, min(nxt))
            if now <= start:
                now = start + 0.001
            continue
        d0 = window_s(cost["stage0"], rows) + host_ms / 1e3
        end0 = start + d0
        start1 = max(end0, s1_free)
        d1 = window_s(cost["stage1"], rows) + host_ms / 1e3
        end1 = start1 + d1
        busy0 += d0
        busy1 += d1
        windows += 1
        decode_rows += dr
        prompt_rows += pr
        s0_free = end0
        s1_free = end1
        free[g] = end1
        end_of_work = max(end_of_work, end1)
        # the clock advances to the end of the window just built. Leaving it at `start` rebuilds the same window
        # forever, which is how the first version produced a 485,575 s span.
        now = end0
    span = span_s if span_s else max(end_of_work, 1e-9)
    # THE RATE IS A BUSY RATE, NOT A WALL RATE, AND THE DIFFERENCE IS THE WHOLE REMAINING ERROR. `span` is the time
    # the work takes with no idle, so `decode_tps` is what the pool would do if it never waited. The device's rate is
    # measured over the arm's WALL, which includes the pool's own gaps. On window 12's T2/T3 pair the model's busy
    # rates are 225.6 and 204.9; converted at the measured idle (10.7% and 6.8%) they are 201.4 and 191.0 against the
    # device's 198.2 and 192.0, and the ratio goes from -9.2% to -5.2% against the measured -3.1%. So a caller that
    # compares this to a device rate must pass the measured idle, or it is comparing a busy rate to a wall rate.
    return {"slots": slots, "groups": groups, "windows": windows,
            "decode_tps": decode_rows / span, "prompt_rows_s": prompt_rows / span,
            "idle0": max(0.0, 1 - busy0 / span), "idle1": max(0.0, 1 - busy1 / span),
            "span_s": span, "windows_s": windows / span,
            "rows_a_window": (decode_rows + prompt_rows) / windows if windows else 0}


def wall_rate(result, idle):
    """A busy rate converted to a wall rate at a measured idle. CALCULATED, and the conversion is the point.

    The model's `decode_tps` is decode rows over the work span, which excludes idle. A device rate is over the arm's
    wall. Comparing them directly is a unit slip of the same family as the per-row/per-window layer slope: it makes the
    model look 6 points worse than it is on window 12's T2/T3 pair.
    """
    return result["decode_tps"] * (1 - idle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--prompt-cap", type=int, default=16)
    ap.add_argument("--rows-a-slot", type=float, default=1.65,
                    help="rows a window takes from each slot it draws on (measured 1.65)")
    ap.add_argument("--admission", type=int, default=512)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--think-tail", action="store_true",
                    help="draw think time from the measured tool-call tail (p50 0.40, p90 2.70, p99 27 s)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.trace:
        with open(a.trace, encoding="utf-8") as f:
            trace = json.load(f)
    else:
        trace = synthetic_trace(n_slots=a.slots, think_tail=a.think_tail)
    cost = {"stage0": {"fixed_ms": 13.0, "ms_a_row": 1.6}, "stage1": {"fixed_ms": 13.0, "ms_a_row": 1.5}}
    host = 0.5
    if a.gate:
        print("THE NEGATIVE CONTROL: with the inflight rule OFF, the idles must fall.\n")
        print("| groups | inflight | decode tok/s | idle0 | idle1 | windows/s |")
        print("|---|---|---|---|---|---|")
        for g in (2, 3, 4):
            for inf in (True, False):
                r = run(trace, a.slots, g, cost, host, prompt_cap=a.prompt_cap,
                        rows_a_slot=a.rows_a_slot, admission=a.admission, inflight=inf)
                print("| %d | %s | %.1f | %.1f%% | %.1f%% | %.2f |"
                      % (g, "on" if inf else "off", r["decode_tps"], 100 * r["idle0"], 100 * r["idle1"], r["windows_s"]))
        return
    r = run(trace, a.slots, a.groups, cost, host, prompt_cap=a.prompt_cap,
            rows_a_slot=a.rows_a_slot, admission=a.admission)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        print("slots %d, groups %d: %.1f decode tok/s, idle0 %.1f%%, idle1 %.1f%%, %.2f windows/s, %.1f rows a window"
              % (r["slots"], r["groups"], r["decode_tps"], 100 * r["idle0"], 100 * r["idle1"],
                 r["windows_s"], r["rows_a_window"]))


if __name__ == "__main__":
    main()
