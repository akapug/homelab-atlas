#!/usr/bin/env python3
"""pool_sim.py: a TRACE REPLAYER of the two-stage pool. It is NOT a model and it ranks nothing.

STATUS, and read this before using it. This tool replays each arm's recorded stage-0 window start times. Those start
times are the pool's OUTPUT, not its input, so the replay reproduces the measured arms by being given their answers.
The negative control proves it: with the per-group inflight rule switched off, every arm's idle and decode are
identical to the digit, because the rule never binds - the start time always comes from the trace.

So the "gate" this tool used to claim is VACUOUS and has been withdrawn. What the tool is still good for:
  - the per-stage cost fits and the host overhead, which are measured from the records and independent of the replay;
  - the warm-up rule (60 s after the first window, or the end of the last cold-read gap over 1 s starting within 120 s),
    which is a real finding about how to read these records - without it b0's span is 32 s too long and its decode
    comes out 159.1 against the measured 173.7;
  - the filler bound, an upper bound on what the idle could carry, which does not depend on the replay at all.

WHAT A REAL MODEL NEEDS, and window 7's record does not have it: per-request arrival times. The record carries
`admit_seq` (the admission order) but `admit_ns` is 0, only 275 of 8,226 windows carry an admit stamp, `pool.json` has
only agent counts, and `per_agent` has turn counts and prompt sizes but no timestamps. A closed-loop model needs the
arrival process as an INPUT; modelling it instead would be a free parameter that can be tuned to reproduce the idles,
which is the same circularity in a different place.

WHY THIS FILE STILL EXISTS. The measurements above are worth keeping, and a tool that says plainly what it cannot do is
better than one that looks like a model. When a window records per-request arrivals, the closed loop can be built here
and the negative control will have something to bite on.

THE MODEL, and every assumption is named beside it:
  - The workload is a REPLAY of the arm's own stage-0 windows: each has an arrival time (its host_begin_ns) and a row
    count (its rows, split into prompt and decode rows). Nothing about the workload is invented.
  - A group is a unit of work that moves stage 0 -> stage 1 -> back to stage 0. With G groups and 2 stages, a group is
    in exactly one place at a time (ASSUMPTION: the engine's own gate, generate.cpp:10536, starts stage 0 only for a
    group that is not inflight).
  - A window costs fixed + per_row x rows on the device, plus a host overhead per window (MEASURED: 0.44-0.72 ms).
  - A group's next stage-0 window needs that group's sampled tokens, i.e. its previous window must have left stage 1
    (ASSUMPTION: the dependency the record shows - in the same-group gaps the next stage-0 window carries the same rows
    as the stage-1 window it waits for).
  - Prompt rows do NOT wait for sampling (ASSUMPTION, and the one the policies test): a prompt chunk of a slot depends
    only on stage-0 state after the previous chunk, so a prompt-only window could run ahead of stage 1.

WHAT IT REPORTS: steady decode tok/s, both stages' idle shares, and prompt rows a second - the same three quantities
window 7 measured, so the gate is a like-for-like comparison.

Usage:
  python3 -I tools/pool_sim.py --gate
  python3 -I tools/pool_sim.py --policies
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
    """A window's device time: the fitted fixed cost plus the fitted per-row cost."""
    return cost["fixed_ms"] + cost["ms_a_row"] * rows


def replay(arm, policy, groups=None, inflight=True):
    """Replay the arm's own window trace through a two-stage pipeline under one policy.

    The trace is a list of (arrival_ms, prompt_rows, decode_rows). Each entry is one stage-0 window's work. The
    simulator assigns each to a group and runs it through the two stages, honouring the dependency: a group's next
    window cannot start stage 0 until its previous window has left stage 1.

    Returns the three measured quantities plus the per-stage busy time.
    """
    G = groups if groups is not None else arm["groups"]
    cost = arm["cost"]
    host = arm["host_overhead_ms"]
    trace = arm["trace"]
    span_ms = arm["span_s"] * 1e3

    # TWO SERVERS, not one serial chain. Stage 0 and stage 1 each run one window at a time and they OVERLAP: stage 1
    # drains window k while stage 0 runs window k+1. The dependency is per group - a group's next stage-0 window needs
    # its previous window out of stage 1 - so a group is free only when its own last window has left stage 1.
    free = [0.0] * G          # when each group may start its next stage-0 window
    s0_free = 0.0             # when stage 0's device is free
    s1_free = 0.0             # when stage 1's device is free
    busy0 = busy1 = 0.0
    decode_rows = prompt_rows = 0.0
    for (arr, pr, dr) in trace:
        rows = pr + dr
        if rows <= 0:
            continue
        g = min(range(G), key=lambda i: free[i])
        # THE NEGATIVE CONTROL. With `inflight` off, a group may start its next stage-0 window without waiting for its
        # previous window to leave stage 1. If the idles do not fall, the rule is not in the model and the model is
        # not testing the mechanism it claims to test.
        start0 = max(arr, free[g] if inflight else 0.0, s0_free)
        d0 = window_ms(cost["stage0"], rows) + host
        end0 = start0 + d0
        # stage 1 takes the window as soon as both it and the window are ready
        start1 = max(end0, s1_free)
        d1 = window_ms(cost["stage1"], rows) + host
        end1 = start1 + d1
        busy0 += d0
        busy1 += d1
        decode_rows += dr
        prompt_rows += pr
        s0_free = end0
        s1_free = end1
        free[g] = end1
    idle0 = max(0.0, 1 - busy0 / span_ms)
    idle1 = max(0.0, 1 - busy1 / span_ms)
    # THE FILLER BOUND, which is the quantity the policies are really about. A prompt chunk does not wait for sampling,
    # so a stage that would otherwise idle can run a prompt-only window ahead. The bound is how many decode rows the
    # idle time could carry if every idle second were filled - an UPPER bound, because it needs pending prompt rows to
    # exist at that moment and the trace's own prompt rows are the supply.
    idle0_ms = max(0.0, span_ms - busy0)
    dec_window_ms = window_ms(cost["stage0"], 8) + host
    filler_rows = idle0_ms / dec_window_ms * 8 if dec_window_ms else 0
    return {"arm": arm["id"], "policy": policy, "groups": G,
            "decode_tps": decode_rows / (span_ms / 1e3),
            "prompt_rows_s": prompt_rows / (span_ms / 1e3),
            "idle0": idle0, "idle1": idle1,
            "filler_bound_rows": filler_rows,
            "filler_bound_gain": filler_rows / decode_rows if decode_rows else None}


def gate(arms):
    """Step 1: does the simulator reproduce each arm's measured steady decode and both idle shares?"""
    out = []
    for a in arms:
        r = replay(a, "today")
        out.append({"arm": a["id"],
                    "decode_measured": a["steady_decode_tps"], "decode_sim": r["decode_tps"],
                    "decode_err": r["decode_tps"] / a["steady_decode_tps"] - 1 if a["steady_decode_tps"] else None,
                    "idle0_measured": a["idle0"], "idle0_sim": r["idle0"],
                    "idle1_measured": a["idle1"], "idle1_sim": r["idle1"]})
    return out


def render_gate(rows):
    out = ["| arm | decode measured | decode sim | err | idle0 measured | idle0 sim | idle1 measured | idle1 sim |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| %s | %.1f | %.1f | %+.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% |"
                   % (r["arm"], r["decode_measured"], r["decode_sim"], 100 * r["decode_err"],
                      100 * r["idle0_measured"], 100 * r["idle0_sim"],
                      100 * r["idle1_measured"], 100 * r["idle1_sim"]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--policies", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    arms = load_arms()
    if a.gate or not a.policies:
        rows = gate(arms)
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            print("STEP 1, THE GATE: does the simulator reproduce the measured arms?\n")
            print(render_gate(rows))
    if a.policies:
        print("\nSTEP 2, THE POLICIES (only meaningful if the gate holds):\n")
        print("| arm | policy | groups | decode tok/s | idle0 | idle1 | prompt rows/s | filler bound gain |")
        print("|---|---|---|---|---|---|---|---|")
        for arm in arms:
            for pol, g in [("today", None), ("groups3", 3), ("groups4", 4)]:
                r = replay(arm, pol, groups=g)
                print("| %s | %s | %d | %.1f | %.1f%% | %.1f%% | %.1f | %+.0f%% |"
                      % (arm["id"], pol, r["groups"], r["decode_tps"], 100 * r["idle0"], 100 * r["idle1"],
                         r["prompt_rows_s"], 100 * (r["filler_bound_gain"] or 0)))


if __name__ == "__main__":
    main()
