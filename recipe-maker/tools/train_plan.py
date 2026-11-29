#!/usr/bin/env python3
"""train_plan.py: what a LoRA/adapter training run costs on a set of cards, from MEASURED rows only.

WHY THIS EXISTS. We have four measured adapter-training rows (data/train-curves.json) and no way to answer "how long
does this run take on these cards, and how do I split the blocks so they finish together". Guessing a step time from
parameters and FLOPs would be a forecast dressed as a plan; this tool refuses to do that. A card with no measured row
is UNMEASURED and is not planned.

WHAT IT COMPUTES, from the rows alone:
  steps            = ceil(examples * epochs / examples_per_step)
  hours a card     = steps * seconds_per_step / 3600, for the card's measured row
  block split      = blocks apportioned to each card in proportion to its measured speed (1 / seconds_per_step), so
                     the cards finish together; the split is reported with the finish-time spread it leaves.

A card whose row is missing, or whose row was measured on a different model, is UNMEASURED: it is listed and excluded,
never given a borrowed number.

Usage:
  python3 -I tools/train_plan.py --examples 512 --tokens-per-example 1024 --epochs 3 --cards rtx6000,mi25
  python3 -I tools/train_plan.py --examples 512 --epochs 3 --cards rtx6000,mi25 --model Qwen3-30B-A3B-Q4_K_S
  python3 -I tools/train_plan.py --list
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CURVES = os.path.join(ROOT, "data", "train-curves.json")


def load_rows(path=CURVES):
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("rows") or []


def pick_row(rows, card, model=None):
    """The measured row for a card, preferring one measured on `model` when a model is named.

    Returns (row, why) - row is None when the card is UNMEASURED, and `why` says which reason applies. A card with
    several rows (the same card measured on two models) is ambiguous without a model, and ambiguity is reported rather
    than resolved by picking the first: a plan built on the wrong row is worse than no plan.
    """
    cands = [r for r in rows if r.get("card") == card]
    if not cands:
        return None, "no measured row for card %r" % card
    if model:
        exact = [r for r in cands if r.get("model") == model]
        if exact:
            return exact[0], None
        return None, ("card %r has measured rows, but none on model %r (it has: %s)"
                      % (card, model, ", ".join(sorted({r.get("model") for r in cands}))))
    if len(cands) > 1:
        return None, ("card %r has %d measured rows on different models (%s); name one with --model"
                      % (card, len(cands), ", ".join(sorted({r.get("model") for r in cands}))))
    return cands[0], None


def plan(rows, cards, examples, tokens_per_example, epochs, model=None, examples_per_step=None):
    """The plan: steps, hours a card, and a block split proportional to measured speed.

    `examples_per_step` defaults to 1: one example a step, which is what every measured row did (one 1024-token window
    a step). A caller that packs several examples into a step must say so, because the measured seconds are per step,
    not per example.
    """
    eps = examples_per_step or 1
    steps = int(math.ceil(examples * epochs / float(eps)))
    planned, unmeasured = [], []
    for c in cards:
        row, why = pick_row(rows, c, model)
        if row is None:
            unmeasured.append({"card": c, "why": why})
            continue
        sec = row.get("seconds_per_step")
        if not sec:
            unmeasured.append({"card": c, "why": "row %r has no seconds_per_step" % row.get("id")})
            continue
        planned.append({
            "card": c,
            "row": row.get("id"),
            "seconds_per_step": sec,
            "hours": steps * sec / 3600.0,
            "peak_card_gib": row.get("peak_card_gib"),
            "n_blocks": row.get("n_blocks") or 0,   # the split below reads this; without it every card gets 0 blocks
            "src": row.get("src"),
        })
    if not planned:
        return {"steps": steps, "planned": [], "unmeasured": unmeasured, "split": None,
                "why": "no card in the list has a measured row; nothing is planned"}
    # the block split: blocks proportional to speed (1 / seconds_per_step), so the cards finish together
    total_blocks = sum(r.get("n_blocks") or 0 for r in planned)
    speeds = [1.0 / p["seconds_per_step"] for p in planned]
    ssum = sum(speeds)
    split, assigned = [], 0
    for i, p in enumerate(planned):
        if i == len(planned) - 1:
            n = total_blocks - assigned          # the last card takes the remainder, so the split sums exactly
        else:
            n = int(round(total_blocks * speeds[i] / ssum))
            assigned += n
        split.append({"card": p["card"], "blocks": n, "hours": p["hours"]})
    # the finish-time spread the split leaves, in hours
    hours = [s["hours"] for s in split]
    spread = max(hours) - min(hours) if hours else 0.0
    return {"steps": steps, "planned": planned, "unmeasured": unmeasured, "split": split,
            "finish_spread_hours": spread, "total_blocks": total_blocks}


def render(res, examples, tokens_per_example, epochs):
    out = []
    out.append("steps: %d  (%d examples x %d epochs)" % (res["steps"], examples, epochs))
    out.append("")
    if res.get("why"):
        out.append("**%s**" % res["why"])
    if res["planned"]:
        out.append("| card | row | s a step | hours | peak card GiB |")
        out.append("|------|-----|----------|-------|---------------|")
        for p in res["planned"]:
            out.append("| %s | %s | %.3f | %.2f | %s |"
                       % (p["card"], p["row"], p["seconds_per_step"], p["hours"],
                          "%.2f" % p["peak_card_gib"] if p.get("peak_card_gib") else "-"))
        out.append("")
        out.append("| card | blocks | hours |")
        out.append("|------|--------|-------|")
        for s in res["split"]:
            out.append("| %s | %d | %.2f |" % (s["card"], s["blocks"], s["hours"]))
        out.append("")
        out.append("finish-time spread: %.2f h over %d blocks" % (res.get("finish_spread_hours", 0), res.get("total_blocks", 0)))
    if res["unmeasured"]:
        out.append("")
        out.append("**UNMEASURED (not planned):**")
        for u in res["unmeasured"]:
            out.append("- %s: %s" % (u["card"], u["why"]))
    return "\n".join(out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--examples", type=int)
    a.add_argument("--tokens-per-example", type=int, default=1024)
    a.add_argument("--epochs", type=float, default=1.0)
    a.add_argument("--cards", default="")
    a.add_argument("--model", default=None)
    a.add_argument("--examples-per-step", type=int, default=None)
    a.add_argument("--list", action="store_true")
    args = a.parse_args()
    rows = load_rows()
    if args.list:
        for r in rows:
            print("%-10s %-28s %-22s %.3f s/step  %s" % (r.get("card"), r.get("model"), r.get("blocks"),
                                                         r.get("seconds_per_step") or 0, r.get("id")))
        return
    if not args.examples or not args.cards:
        sys.exit("need --examples and --cards (or --list)")
    cards = [c.strip() for c in args.cards.split(",") if c.strip()]
    res = plan(rows, cards, args.examples, args.tokens_per_example, args.epochs,
               model=args.model, examples_per_step=args.examples_per_step)
    print(render(res, args.examples, args.tokens_per_example, args.epochs))


if __name__ == "__main__":
    main()
