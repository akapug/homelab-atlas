#!/usr/bin/env python3
"""test_train_plan.py: the training calculator's arithmetic, and its refusals.

The refusals are the point. A calculator that quietly borrows a number for a card it has no measurement for is worse
than no calculator, so most of these tests are about what it declines to do.

Run: python3 -I tests/test_train_plan.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import train_plan  # noqa: E402


ROWS = [
    {"id": "a", "card": "fast", "model": "m1", "n_blocks": 4, "seconds_per_step": 2.0, "peak_card_gib": 6.0, "src": "s"},
    {"id": "b", "card": "slow", "model": "m1", "n_blocks": 4, "seconds_per_step": 4.0, "peak_card_gib": 6.0, "src": "s"},
    {"id": "c", "card": "fast", "model": "m2", "n_blocks": 1, "seconds_per_step": 9.0, "peak_card_gib": 3.0, "src": "s"},
]


class TheArithmetic(unittest.TestCase):
    def test_steps_are_examples_times_epochs(self):
        res = train_plan.plan(ROWS, ["fast"], 100, 1024, 3, model="m1")
        self.assertEqual(res["steps"], 300)

    def test_hours_are_steps_times_seconds(self):
        res = train_plan.plan(ROWS, ["fast"], 100, 1024, 3, model="m1")
        # 300 steps x 2.0 s = 600 s = 0.1667 h
        self.assertAlmostEqual(res["planned"][0]["hours"], 600 / 3600.0, places=6)

    def test_examples_per_step_divides_the_step_count(self):
        res = train_plan.plan(ROWS, ["fast"], 100, 1024, 1, model="m1", examples_per_step=4)
        self.assertEqual(res["steps"], 25)

    def test_the_split_sums_to_the_total_blocks(self):
        res = train_plan.plan(ROWS, ["fast", "slow"], 10, 1024, 1, model="m1")
        self.assertEqual(sum(s["blocks"] for s in res["split"]), res["total_blocks"])

    def test_the_split_gives_the_faster_card_more_blocks(self):
        res = train_plan.plan(ROWS, ["fast", "slow"], 10, 1024, 1, model="m1")
        by = {s["card"]: s["blocks"] for s in res["split"]}
        self.assertGreater(by["fast"], by["slow"],
                           "the card at 2.0 s a step must take more blocks than the one at 4.0 s a step")


class TheRefusals(unittest.TestCase):
    def test_a_card_with_no_row_is_unmeasured_and_not_planned(self):
        res = train_plan.plan(ROWS, ["fast", "ghost"], 10, 1024, 1, model="m1")
        self.assertEqual([p["card"] for p in res["planned"]], ["fast"])
        self.assertEqual([u["card"] for u in res["unmeasured"]], ["ghost"])
        self.assertIn("no measured row", res["unmeasured"][0]["why"])

    def test_a_card_measured_on_another_model_is_unmeasured_not_borrowed(self):
        # "fast" has rows on m1 and m2; asking for m3 must not fall back to either
        res = train_plan.plan(ROWS, ["fast"], 10, 1024, 1, model="m3")
        self.assertEqual(res["planned"], [])
        self.assertIn("none on model", res["unmeasured"][0]["why"])

    def test_an_ambiguous_card_without_a_model_is_refused(self):
        # "fast" has two rows on different models; without --model the tool must not pick one
        res = train_plan.plan(ROWS, ["fast"], 10, 1024, 1)
        self.assertEqual(res["planned"], [])
        self.assertIn("name one with --model", res["unmeasured"][0]["why"])

    def test_no_measured_card_means_no_plan(self):
        res = train_plan.plan(ROWS, ["ghost"], 10, 1024, 1)
        self.assertEqual(res["planned"], [])
        self.assertIsNone(res["split"])
        self.assertIn("nothing is planned", res["why"])

    def test_a_row_without_seconds_is_unmeasured(self):
        rows = [{"id": "x", "card": "c", "model": "m", "n_blocks": 1, "seconds_per_step": None}]
        res = train_plan.plan(rows, ["c"], 10, 1024, 1, model="m")
        self.assertEqual(res["planned"], [])
        self.assertIn("no seconds_per_step", res["unmeasured"][0]["why"])


class TheRealFile(unittest.TestCase):
    def test_the_shipped_rows_all_carry_a_source_and_a_tag(self):
        rows = train_plan.load_rows()
        self.assertGreater(len(rows), 0, "data/train-curves.json has no rows")
        for r in rows:
            self.assertTrue(r.get("src"), "row %r has no src" % r.get("id"))
            self.assertEqual(r.get("tag"), "MEASURED", "row %r is not tagged MEASURED" % r.get("id"))
            self.assertTrue(r.get("seconds_per_step"), "row %r has no measured step time" % r.get("id"))

    def test_the_two_smoke_cards_plan_together(self):
        rows = train_plan.load_rows()
        res = train_plan.plan(rows, ["rtx6000", "mi25"], 32, 1024, 1, model="Qwen3-30B-A3B-Q4_K_S")
        self.assertEqual(len(res["planned"]), 2)
        self.assertEqual(res["unmeasured"], [])
        # the RTX 6000 measured 1.79 s a step against the MI25's 2.46, so it takes more blocks
        by = {s["card"]: s["blocks"] for s in res["split"]}
        self.assertGreater(by["rtx6000"], by["mi25"])


if __name__ == "__main__":
    unittest.main()
