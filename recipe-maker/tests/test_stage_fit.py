#!/usr/bin/env python3
"""test_stage_fit.py: the stage VRAM fit's form, its check, and its refusals.

The fit is exact by construction - the engine's size terms are linear in context - so the tests are about the form
holding and about the tool refusing to answer when it does not. The linearity check is the important one: if the engine
ever gains a non-linear term, the fit must fail loudly rather than absorb it.

Run: python3 -I tests/test_stage_fit.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import stage_fit  # noqa: E402

# The engine's size script lives in the homelab checkout, which a fab node does not mount. The tests that need it are
# skipped there rather than failing: a missing input is not a broken fit, and a red suite for an unmounted path teaches
# nobody anything.
HAVE_ENGINE = os.path.exists(stage_fit.VRAM) and os.path.exists(stage_fit.SPEC)
needs_engine = unittest.skipUnless(HAVE_ENGINE, "the engine's size script is not mounted on this node")


@needs_engine
class TheForm(unittest.TestCase):
    def test_the_fit_reproduces_the_engine_at_a_third_point(self):
        # the fit is solved from two samples and checked against a third; the check must pass
        f = stage_fit.fit(12, 32)
        self.assertLess(abs(f["check_predicted"] - f["check_actual"]), 0.02,
                        "the form is not linear: predicted %.3f, engine %.3f"
                        % (f["check_predicted"], f["check_actual"]))

    def test_the_fixed_part_does_not_depend_on_context(self):
        # routed experts and dense weights are context-independent, so the intercept is the same at any layer count
        # for the same layers; the SLOPE is what changes with layers
        f12 = stage_fit.fit(12, 32)
        f8 = stage_fit.fit(8, 32)
        self.assertLess(f8["fixed_gib"], f12["fixed_gib"], "fewer layers must need less fixed memory")
        self.assertLess(f8["per_cell_gib"], f12["per_cell_gib"], "fewer layers must need less per-cell memory")

    def test_the_slope_follows_the_qsa_layer_count_not_the_layer_count(self):
        # The slope is NOT proportional to the layer count: only the QSA (full-attention) layers carry K/V, and the
        # first N layers of the spec are not a uniform mix. 6 layers is 5 GDN + 1 QSA, 12 is 9 GDN + 3 QSA, so the
        # slope ratio is 3.0, not 2.0. A test asserting 2.0 would have been wrong about the engine.
        f12 = stage_fit.fit(12, 32)
        f6 = stage_fit.fit(6, 32)
        ratio = f12["per_cell_gib"] / f6["per_cell_gib"]
        self.assertAlmostEqual(ratio, 3.0, delta=0.15,
                               msg="12 layers has 3 QSA against 6 layers' 1, so the slope ratio is about 3, got %.2f" % ratio)
        self.assertNotAlmostEqual(ratio, 2.0, delta=0.15,
                                  msg="the slope must NOT be proportional to the layer count")

    def test_the_slope_is_proportional_to_slots(self):
        # a cell is a slot a token, so doubling the slots doubles the per-cell cost
        f32 = stage_fit.fit(12, 32)
        f16 = stage_fit.fit(12, 16)
        self.assertAlmostEqual(f32["per_cell_gib"] / f16["per_cell_gib"], 2.0, delta=0.05,
                               msg="the per-cell slope must scale with the slot count")


@needs_engine
class TheCrossover(unittest.TestCase):
    def test_the_crossover_is_where_the_band_stops_fitting(self):
        f = stage_fit.fit(12, 32)
        for free in (stage_fit.FREE_WITH_EMBED_GIB, stage_fit.FREE_EMBED_MOVED_GIB):
            ctx = stage_fit.largest_ctx(f, free)
            at = f["fixed_gib"] + f["per_cell_gib"] * ctx + stage_fit.BAND_GIB
            self.assertLessEqual(at, free + 1e-6, "the crossover must fit at %d cells" % ctx)
            over = f["fixed_gib"] + f["per_cell_gib"] * (ctx + 1024) + stage_fit.BAND_GIB
            self.assertGreater(over, free, "1024 cells past the crossover must not fit")

    def test_moving_the_embed_service_buys_context(self):
        f = stage_fit.fit(12, 32)
        with_embed = stage_fit.largest_ctx(f, stage_fit.FREE_WITH_EMBED_GIB)
        moved = stage_fit.largest_ctx(f, stage_fit.FREE_EMBED_MOVED_GIB)
        self.assertGreater(moved, with_embed, "moving the embed service must allow more context")
        # the difference is the embed service's 5 GiB, at the per-cell slope
        expected = int(5.0 / f["per_cell_gib"])
        self.assertAlmostEqual(moved - with_embed, expected, delta=expected * 0.05)


class TheRefusals(unittest.TestCase):
    def test_a_non_linear_engine_fails_loudly(self):
        # if the engine ever gains a term that is not linear in cells, the fit must raise rather than absorb it
        real = stage_fit.derived_gib
        try:
            def quadratic(layers, slots, ctx, vram=None, spec=None):
                return real(layers, slots, ctx) + (ctx / 1e6) ** 2
            stage_fit.derived_gib = quadratic
            with self.assertRaises(RuntimeError):
                stage_fit.fit(12, 32)
        finally:
            stage_fit.derived_gib = real

    def test_the_band_is_the_top_of_the_estimate(self):
        # the answer must be conservative: the band is the TOP of the dense/shared and workspace estimates
        self.assertAlmostEqual(stage_fit.BAND_GIB, 0.78 + 1.5, places=6)


if __name__ == "__main__":
    unittest.main()
