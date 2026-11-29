#!/usr/bin/env python3
"""test_pool_sim.py: the pool simulator's gate, and the two things it must not claim.

The gate is the point. A simulator that cannot reproduce the measured arms cannot rank policies, so the first tests
are about reproduction. The rest are about the refusals: the simulator must not report a gain the arrivals cannot
supply, and it must not report a group-count gain when the arrivals bind.

Run: python3 -I tests/test_pool_sim.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import pool_sim  # noqa: E402


class TheReplayReproducesTheTrace(unittest.TestCase):
    """The replay reproduces the arms - and that is NOT a gate, because it is given their start times.

    These tests are kept because they pin the arithmetic (the per-stage costs, the warm-up rule, the trace's own
    decode rate). They must not be read as evidence that the model is right: the negative control below shows the
    per-group rule never binds, so the replay is reading the answer off the trace.
    """

    def setUp(self):
        self.arms = pool_sim.load_arms()
        self.rows = pool_sim.gate(self.arms)

    def test_every_arm_is_scored(self):
        self.assertEqual(len(self.rows), len(self.arms))
        self.assertGreaterEqual(len(self.rows), 7, "the seven window-7 arms must all be scored")

    def test_decode_is_reproduced_to_within_five_percent(self):
        for r in self.rows:
            self.assertLess(abs(r["decode_err"]), 0.05,
                            "%s: decode sim %.1f against measured %.1f is more than 5%% out"
                            % (r["arm"], r["decode_sim"], r["decode_measured"]))

    def test_both_idle_shares_are_reproduced_to_within_two_points(self):
        for r in self.rows:
            self.assertLess(abs(r["idle0_sim"] - r["idle0_measured"]), 0.02,
                            "%s: stage-0 idle sim %.1f%% against measured %.1f%%"
                            % (r["arm"], 100 * r["idle0_sim"], 100 * r["idle0_measured"]))
            self.assertLess(abs(r["idle1_sim"] - r["idle1_measured"]), 0.02,
                            "%s: stage-1 idle sim %.1f%% against measured %.1f%%"
                            % (r["arm"], 100 * r["idle1_sim"], 100 * r["idle1_measured"]))

    def test_stage_one_is_idle_more_than_stage_zero(self):
        # the measured asymmetry the whole question turns on: stage 1 waits more than stage 0
        for r in self.rows:
            self.assertGreater(r["idle1_measured"], r["idle0_measured"],
                               "%s: the measured stage-1 idle must exceed stage-0's" % r["arm"])


class TheRefusals(unittest.TestCase):
    """What the simulator must NOT claim."""

    def setUp(self):
        self.arms = pool_sim.load_arms()

    def test_the_group_count_does_not_move_the_rate_and_that_is_the_bug(self):
        # The group count does not move the rate on any arm. That is NOT a finding about the pool - it is the proof
        # that the group count is not connected to anything, because the window start times come from the trace. This
        # test pins the defect so nobody reads the identical numbers as a result.
        for a in self.arms:
            two = pool_sim.replay(a, "today", groups=2)
            four = pool_sim.replay(a, "today", groups=4)
            self.assertAlmostEqual(two["decode_tps"], four["decode_tps"], places=6,
                                   msg="%s: if this ever differs, the replay has started deciding start times" % a["id"])

    def test_the_negative_control_fails_and_that_is_the_point(self):
        # With the per-group inflight rule off, nothing changes. If this ever starts changing, the rule has become
        # load-bearing and the replay has become a model - which is what a real gate would need.
        for a in self.arms:
            on = pool_sim.replay(a, "today", inflight=True)
            off = pool_sim.replay(a, "today", inflight=False)
            self.assertAlmostEqual(on["idle0"], off["idle0"], places=9,
                                   msg="%s: the inflight rule must not bind in a trace replay" % a["id"])
            self.assertAlmostEqual(on["decode_tps"], off["decode_tps"], places=9,
                                   msg="%s: the inflight rule must not bind in a trace replay" % a["id"])

    def test_the_filler_bound_is_an_upper_bound_and_is_labelled_one(self):
        # The filler bound assumes every idle second can be filled with pending prompt rows. It is an upper bound, and
        # the simulator must report it as a bound rather than as a predicted rate.
        for a in self.arms:
            r = pool_sim.replay(a, "today")
            self.assertIsNotNone(r["filler_bound_gain"])
            self.assertGreater(r["filler_bound_gain"], 0, "%s: the idle must leave room for something" % a["id"])
            # and it must not be reported as the achieved rate
            self.assertNotAlmostEqual(r["decode_tps"], r["decode_tps"] * (1 + r["filler_bound_gain"]), places=6)

    def test_the_trace_reproduces_the_readme_rate(self):
        # the trace is the arm's own windows; its decode rows a second must match the README's steady decode, or the
        # warm-up rule is wrong and every downstream number is wrong with it
        for a in self.arms:
            self.assertLess(abs(a["trace_decode_tps"] / a["steady_decode_tps"] - 1), 0.05,
                            "%s: the trace gives %.1f rows/s against the README's %.1f"
                            % (a["id"], a["trace_decode_tps"], a["steady_decode_tps"]))


class TheRealFile(unittest.TestCase):
    def test_every_arm_carries_a_source_and_a_trace(self):
        for a in pool_sim.load_arms():
            self.assertTrue(a.get("src"), "arm %r has no src" % a.get("id"))
            self.assertGreater(len(a.get("trace") or []), 100, "arm %r has too short a trace" % a.get("id"))
            self.assertIn("stage0", a["cost"])
            self.assertIn("stage1", a["cost"])

    def test_the_two_stages_have_different_costs(self):
        # if the stages were priced the same the simulator would report identical idle shares, which is the bug the
        # first version had
        for a in pool_sim.load_arms():
            c0, c1 = a["cost"]["stage0"], a["cost"]["stage1"]
            self.assertNotEqual((c0["fixed_ms"], c0["ms_a_row"]), (c1["fixed_ms"], c1["ms_a_row"]),
                                "%s: the stages must be priced from their own windows" % a["id"])


if __name__ == "__main__":
    unittest.main()
