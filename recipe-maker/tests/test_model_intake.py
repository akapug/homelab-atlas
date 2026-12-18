#!/usr/bin/env python3
"""test_model_intake.py: the three intake fixes, each with the case that was wrong before.

Every test here names the model shape that exposed the bug, so a regression reads as "the Hy4 case broke again"
rather than as an abstract assertion.

Run: python3 -I tests/test_model_intake.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "probe"))

import model_intake as mi  # noqa: E402


class ExpertWidthIsNotHiddenSize(unittest.TestCase):
    """FIX (a): Hy4-flash has experts 1536 wide inside a 3072 model. Assuming width == hidden doubled P."""

    def _rows(self, width, hidden):
        # a gate tensor is [width, hidden]; a down tensor is [hidden, width]
        return [
            ["blk.0.ffn_gate_exps.weight", [width, hidden], "Q4_K", 1000],
            ["blk.0.ffn_up_exps.weight", [width, hidden], "Q4_K", 1000],
            ["blk.0.ffn_down_exps.weight", [hidden, width], "Q4_K", 1000],
        ]

    def test_the_expert_width_comes_from_the_tensor_dims(self):
        shape = {"gguf": True, "name": "t", "hidden": 3072, "expert_ff": 3072, "block_count": 1}
        out = mi.summarise(self._rows(1536, 3072), shape, "test")
        # 3 x hidden 3072 x expert width 1536 = 14,155,776 / 2 = 7,077,888
        self.assertEqual(out["P"], 3 * 3072 * 1536)
        self.assertIn("expert width 1536", out["P_src"])

    def test_the_old_assumption_would_have_doubled_it(self):
        shape = {"gguf": True, "name": "t", "hidden": 3072, "expert_ff": 3072, "block_count": 1}
        out = mi.summarise(self._rows(1536, 3072), shape, "test")
        wrong = 3 * 3072 * 3072
        self.assertNotEqual(out["P"], wrong)
        self.assertEqual(out["P"] * 2, wrong, "the fix must halve the old number, not change it by some other factor")

    def test_a_square_expert_still_reads_correctly(self):
        # when width == hidden the fix must not change the answer
        shape = {"gguf": True, "name": "t", "hidden": 2048, "expert_ff": 2048, "block_count": 1}
        out = mi.summarise(self._rows(2048, 2048), shape, "test")
        self.assertEqual(out["P"], 3 * 2048 * 2048)


class StackedFusedExpertsVoteTheirWidth(unittest.TestCase):
    """ccore/Inkling-2-Mini-3D-Coder (11-29): stacked [.., .., E] tensors with a fused gate_up 2 x width == hidden. The
    E dim was counted as a width, the vote tied 24:24 and the file's tensor order chose P (F16 128, Q4_K_M 1152)."""

    def _rows(self, gate_up_first):
        rows = []
        for ly in range(4):
            gu = ["blk.%d.ffn_gate_up_exps.weight" % ly, [2304, 2304, 128], "F16", 1000]
            dn = ["blk.%d.ffn_down_exps.weight" % ly, [1152, 2304, 128], "F16", 1000]
            rows += [gu, dn] if gate_up_first else [dn, gu]
        return rows

    def test_either_tensor_order_reads_width_1152(self):
        shape = {"gguf": True, "name": "t", "hidden": 2304, "expert_ff": 1152, "block_count": 4, "E": 128, "k": 8}
        for first in (True, False):
            out = mi.summarise(self._rows(first), shape, "test")
            self.assertEqual(out["P"], 3 * 2304 * 1152, "gate_up first" if first else "down first")


class SlidingWindowLayersHoldAFixedCache(unittest.TestCase):
    """FIX (b): Hy4-flash has 12 global-attention layers of 42. Counting all 42 as growing overstated KV 3.5x."""

    def test_only_the_global_layers_grow_with_context(self):
        r = mi.kv_estimate(42, 8, 128, sliding_layers=30, sliding_window=4096, src="test")
        self.assertEqual(r["tag"], mi.R)
        self.assertEqual(r["global_layers"], 12)
        self.assertEqual(r["sliding_layers"], 30)
        # v (the bytes that grow a token) is the 12 global layers only
        self.assertEqual(r["v"], 12 * 8 * (128 + 128) * 2)

    def test_the_fixed_part_is_the_window_times_the_per_layer_bytes(self):
        r = mi.kv_estimate(42, 8, 128, sliding_layers=30, sliding_window=4096, src="test")
        per_layer = 8 * (128 + 128) * 2
        self.assertEqual(r["fixed"], 30 * per_layer * 4096)

    def test_the_old_count_would_have_been_the_whole_model(self):
        r = mi.kv_estimate(42, 8, 128, sliding_layers=30, sliding_window=4096, src="test")
        old = 42 * 8 * (128 + 128) * 2          # every layer growing, the pre-fix answer
        self.assertEqual(r["v"], old * 12 // 42)

    def test_no_sliding_layers_keeps_the_old_behaviour(self):
        r = mi.kv_estimate(12, 8, 128, src="test")
        self.assertEqual(r["v"], 12 * 8 * (128 + 128) * 2)
        self.assertEqual(r["fixed"], 0)

    def test_sliding_layers_without_a_window_is_unknown_not_guessed(self):
        r = mi.kv_estimate(42, 8, 128, sliding_layers=30, src="test")
        self.assertEqual(r["tag"], mi.U)
        self.assertIn("sliding_window", r["src"])

    def test_more_sliding_layers_than_attention_layers_is_refused(self):
        r = mi.kv_estimate(12, 8, 128, sliding_layers=20, sliding_window=4096, src="test")
        self.assertEqual(r["tag"], mi.U)
        self.assertIn("exceeds", r["src"])


class LookupTablesCarryTheirReadCost(unittest.TestCase):
    """FIX (c): a 59 GiB table that reads ~6 KB a token must not be forced into VRAM by its on-disk size."""

    def _rows(self):
        return [
            ["blk.1.engram_embd.weight", [1000000, 64], "Q8_0", 59 * mi.GiB],
            ["blk.0.ffn_gate_exps.weight", [1536, 3072], "Q4_K", 1000],
        ]

    def test_the_lookup_class_is_its_own_class(self):
        self.assertIn("engram_table", mi.LOOKUP)
        self.assertIn("engram_table", mi.NOT_DENSE)

    def test_the_read_cost_is_a_field_when_the_source_gives_it(self):
        shape = {"gguf": True, "name": "t", "hidden": 3072, "block_count": 2,
                 "lookup_rows_per_token": 96, "lookup_row_bytes": 64}
        out = mi.summarise(self._rows(), shape, "test")
        self.assertEqual(out["lookup_bytes_read_per_token"]["v"], 96 * 64)
        self.assertEqual(out["lookup_bytes_read_per_token"]["tag"], mi.R)

    def test_without_a_row_width_the_read_cost_is_unknown_not_the_disk_size(self):
        shape = {"gguf": True, "name": "t", "hidden": 3072, "block_count": 2}
        out = mi.summarise(self._rows(), shape, "test")
        self.assertEqual(out["lookup_bytes_read_per_token"]["tag"], mi.U)
        self.assertIsNone(out["lookup_bytes_read_per_token"]["v"],
                          "an unknown read cost must be null, never the on-disk size")
        self.assertIn("unknown", out["lookup_bytes_read_per_token"]["src"])

    def test_the_disk_size_is_still_reported_separately(self):
        shape = {"gguf": True, "name": "t", "hidden": 3072, "block_count": 2}
        out = mi.summarise(self._rows(), shape, "test")
        self.assertAlmostEqual(out["lookup_bytes_on_disk"]["v"], 59 * mi.GiB, delta=1)


class CardsNameNoHomeDirectory(unittest.TestCase):
    """Four header intakes (Dream-Coder 7B, Ling-mini-2.0, LLaDA2.1-mini x2) wrote the GGUF's full home path into src; the
    export rewrote it, but the source cards carried the account name. The intake folds a home directory to ~/ now."""

    HOME = __import__("re").compile(r"/(?:home|Users)/[A-Za-z][A-Za-z0-9._-]*/")

    def test_the_intake_folds_any_home_directory(self):
        for top in ("home", "Users"):
            p = os.path.join("/", top, "someone", "dllm", "models", "x.gguf")
            self.assertEqual(mi.src_path(p), "~/dllm/models/x.gguf")
        self.assertEqual(mi.src_path("/mnt/bulk/models/x.gguf"), "/mnt/bulk/models/x.gguf")

    def test_no_model_card_carries_a_home_path(self):
        d = os.path.join(ROOT, "data", "models")
        hits = [(f, i) for f in sorted(os.listdir(d)) if f.endswith(".json")
                for i, line in enumerate(open(os.path.join(d, f), encoding="utf-8"), 1) if self.HOME.search(line)]
        self.assertEqual(hits, [])


class MistralConsolidatedFormat(unittest.TestCase):
    """NemoChonk Nano (12-16) ships params.json, no config.json: --hf read nothing. Its experts are squared-ReLU pairs
    (w1 up, w2 down) of 768 -> 4096 in a 3072 model: P is 2 x 768 x 4096, where 3 x hidden x width gave 3 x 3072 x 4096."""

    PARAMS = {"dim": 3072, "n_layers": 6, "head_dim": 256, "n_heads": 16, "n_kv_heads": 1, "ffn_type": "squared_relu",
              "moe": {"num_experts": 512, "num_experts_per_tok": 10, "expert_hidden_dim": 4096, "expert_latent_dim": 768,
                      "num_shared_experts": 1},
              "dsa": {"topk": 2048, "head_dim": 128, "fp8_kv_cache": True}, "mtp": {"n_layers": 1},
              "hybrid_layer_pattern": "M-*EME"}

    def _rows(self):
        return [["layers.3.experts.0.w1.weight", [4096, 384], "U8", 1572864],
                ["layers.3.experts.0.w2.weight", [768, 2048], "U8", 1572864],
                ["layers.5.experts.0.w1.weight", [4096, 384], "U8", 1572864],
                ["layers.5.experts.0.w2.weight", [768, 2048], "U8", 1572864],
                ["layers.3.gate.weight", [512, 3072], "BF16", 3145728],
                ["layers.0.attention.wk.weight", [9216, 3072], "BF16", 56623104],
                ["layers.2.attention.wk.weight", [256, 3072], "BF16", 1572864],
                ["mtp_layers.0.experts.0.w1.weight", [4096, 384], "U8", 1572864],
                ["patch_merger.merging_layer.weight", [2048, 8192], "BF16", 33554432]]

    def test_expert_shape_is_two_matrices_of_the_latent(self):
        rows, shape = mi.from_mistral(self.PARAMS, self._rows(), "test", 1)
        out = mi.summarise(rows, shape, "test")
        self.assertEqual(out["P"], 2 * 768 * 4096)
        self.assertEqual((out["L"], out["E"], out["k"]), (2, 512, 10))
        self.assertEqual(out["layers"]["v"]["linear_attention"], [0, 4])

    def test_router_mtp_and_vision_tensors_leave_the_dense_part(self):
        rows, shape = mi.from_mistral(self.PARAMS, self._rows(), "test", 1)
        out = mi.summarise(rows, shape, "test")
        g = out["intake"]["gib_by_class"]
        self.assertIn("router", g)
        self.assertIn("mtp", g)
        self.assertIn("vision", g)
        self.assertIn("linear_attention", g)       # layer 0 is an M sublayer
        self.assertNotIn("other", g)

    def test_kv_counts_only_the_sparse_attention_sublayers(self):
        _, shape = mi.from_mistral(self.PARAMS, self._rows(), "test", 1)
        self.assertEqual(shape["kv"]["v"], 1 * 1 * (256 + 256) * 2)   # one * sublayer, one KV head, f16
        self.assertEqual(shape["kv"]["tag"], "ESTIMATE")


if __name__ == "__main__":
    unittest.main()