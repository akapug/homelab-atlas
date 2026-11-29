#!/usr/bin/env python3
"""stage_fit.py: the VRAM a stage of N layers needs, as a function of context, from the engine's own size formulas.

WHY THIS EXISTS. The third-stage harness needs to ask "does a 12-layer stage with 32 slots of state fit the RTX 6000 at
this context, and at what context does it stop fitting". Sampling the engine's formula at two points answers it for
those two points; this answers it for any context, and gives the crossover.

THE FORM, and it is exact rather than fitted: the engine's size terms are linear in context. Routed experts and the
dense weights do not depend on context at all; K/V + indexer keys and the GDN state are linear in cells. So

    derived_gib(ctx) = fixed_gib + per_cell_gib x ctx

with `fixed_gib` the context-independent part (routed experts for the layers held) and `per_cell_gib` the K/V and state
slope. Both are read from the engine's own formulas by running stage_vram.py at two contexts and solving - so this tool
does not restate the formulas, it uses them.

WHAT IS CALCULATED AND WHAT IS MEASURED. The derived bytes are CALCULATED from the engine's formulas (plan.hpp's
kv_bytes_per_token and state_bytes, kv_q8.hpp's kv_q8_bytes_per_cell). The free memory is MEASURED. The dense/shared
and workspace allowance is an ESTIMATE band, and this tool uses its TOP so the answer is conservative. No stage has been
loaded at these sizes.

Usage:
  python3 -I tools/stage_fit.py --layers 12 --slots 32 --ctx 65536
  python3 -I tools/stage_fit.py --layers 12 --slots 32 --crossover
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# the engine's own size script and the stage-0 spec, from the xstack probe's results dir
# the homelab checkout, which holds the engine's size script and the stage-0 spec. An absolute default with an
# environment override, because a relative path from this repo does not reach it.
HOMELAB = os.environ.get("HOMELAB_REPO") or os.path.join(os.path.expanduser("~"), "dev", "akapug", "homelab")
VRAM = os.path.join(HOMELAB, "b70-rig", "bench", "results", "xstack-nvidia-kernels-2026-11-18", "stage_vram.py")
SPEC = os.path.join(HOMELAB, "b70-rig", "bench", "results", "xstack-nvidia-kernels-2026-11-18", "scripts", "spec-s0.txt")
# the RTX 6000's free memory, MEASURED: 23,040 MiB total, the embed service holds 5,004 MiB and could move
FREE_WITH_EMBED_GIB = 17.08
FREE_EMBED_MOVED_GIB = 22.08
# the ESTIMATE band's top, used so the answer is conservative
BAND_GIB = 0.78 + 1.5


def derived_gib(layers, slots, ctx, vram=VRAM, spec=SPEC):
    """The engine's derived bytes for a stage, in GiB. CALCULATED, not measured."""
    out = subprocess.run([sys.executable, "-I", vram, spec, str(layers), str(slots), str(ctx)],
                         capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if "derived total" in line:
            return float(line.split()[2])
    raise RuntimeError("stage_vram.py gave no derived total for %d layers, %d slots, %d cells: %s"
                       % (layers, slots, ctx, out.stderr[-400:]))


def fit(layers, slots, vram=VRAM, spec=SPEC):
    """Solve derived_gib = fixed + per_cell x ctx from two samples of the engine's own formula.

    Two points are enough because the form is linear by construction: the context-independent terms (routed experts,
    dense weights) do not move with cells, and the context-dependent ones (K/V, indexer keys, GDN state) are linear in
    cells. The fit is checked against a third sample so a non-linear surprise fails loudly rather than being absorbed.
    """
    c1, c2, c3 = 16384, 65536, 131072
    d1, d2, d3 = derived_gib(layers, slots, c1, vram, spec), derived_gib(layers, slots, c2, vram, spec), \
        derived_gib(layers, slots, c3, vram, spec)
    per_cell = (d2 - d1) / (c2 - c1)
    fixed = d1 - per_cell * c1
    predicted = fixed + per_cell * c3
    if abs(predicted - d3) > 0.02:
        raise RuntimeError("the form is not linear: predicted %.3f at %d cells, the engine gives %.3f"
                           % (predicted, c3, d3))
    return {"fixed_gib": fixed, "per_cell_gib": per_cell, "layers": layers, "slots": slots,
            "check_at": c3, "check_predicted": predicted, "check_actual": d3}


def largest_ctx(f, free_gib, band=BAND_GIB):
    """The largest context whose derived bytes plus the estimate band fit `free_gib`."""
    return int((free_gib - band - f["fixed_gib"]) / f["per_cell_gib"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--crossover", action="store_true")
    a = ap.parse_args()
    f = fit(a.layers, a.slots)
    print("%d layers, %d slots: derived = %.3f GiB + %.6e GiB a cell" % (a.layers, a.slots, f["fixed_gib"], f["per_cell_gib"]))
    print("  the form is checked at %d cells: predicted %.3f, the engine gives %.3f" % (f["check_at"], f["check_predicted"], f["check_actual"]))
    if a.ctx:
        d = f["fixed_gib"] + f["per_cell_gib"] * a.ctx
        print("  at %d cells: %.2f GiB derived, %.2f with the estimate band's top (%.2f)" % (a.ctx, d, d + BAND_GIB, BAND_GIB))
        for free, label in ((FREE_WITH_EMBED_GIB, "beside the embed service"), (FREE_EMBED_MOVED_GIB, "embed moved")):
            print("    fits %s (%.2f GiB): %s" % (label, free, "yes" if d + BAND_GIB <= free else "NO"))
    if a.crossover:
        for free, label in ((FREE_WITH_EMBED_GIB, "beside the embed service"), (FREE_EMBED_MOVED_GIB, "embed moved")):
            print("  largest context that fits %s (%.2f GiB): %d cells" % (label, free, largest_ctx(f, free)))


if __name__ == "__main__":
    main()
