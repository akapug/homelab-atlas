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


class NemotronHHybridPattern(unittest.TestCase):
    """Nemotron-Labs Cascade-3 (12-18, nemotron_h): no layer_types, one hybrid_override_pattern character a layer, tensors
    under backbone., relu2 experts (up and down only). Before: no MoE layer found (backbone. kept layer_of from reading
    the layer), P counted a gate matrix, and all 52 layers were taken as attention (KV 53,248 B a token, not 6,144)."""

    CFG = {"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "num_hidden_layers": 6,
           "hybrid_override_pattern": "ME*EM-", "hidden_size": 2688, "n_routed_experts": 128, "num_experts_per_tok": 6,
           "moe_intermediate_size": 1856, "n_shared_experts": 1, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128}

    def _rows(self):
        return [["backbone.embeddings.weight", [131072, 2688], "BF16", 704643072],
                ["backbone.layers.0.mixer.in_proj.weight", [10304, 2688], "BF16", 55394304],
                ["backbone.layers.0.mixer.A_log", [64], "BF16", 128],
                ["backbone.layers.1.mixer.experts.0.up_proj.weight", [1856, 2688], "BF16", 9977856],
                ["backbone.layers.1.mixer.experts.0.down_proj.weight", [2688, 1856], "BF16", 9977856],
                ["backbone.layers.1.mixer.gate.weight", [128, 2688], "BF16", 688128],
                ["backbone.layers.1.mixer.shared_experts.up_proj.weight", [3712, 2688], "BF16", 19955712],
                ["backbone.layers.2.mixer.q_proj.weight", [4096, 2688], "BF16", 22020096],
                ["backbone.layers.3.mixer.experts.0.up_proj.weight", [1856, 2688], "BF16", 9977856],
                ["lm_head.weight", [131072, 2688], "BF16", 704643072]]

    def test_moe_layers_and_two_matrix_experts(self):
        rows, shape = mi.from_hf(self.CFG, self._rows(), "test", 1)
        out = mi.summarise(rows, shape, "test")
        self.assertEqual(out["layer_ids"], [1, 3])
        self.assertEqual(out["P"], 2 * 2688 * 1856)
        self.assertEqual(out["layers"]["v"]["linear_attention"], [0, 4])

    def test_kv_counts_only_the_star_layers(self):
        _, shape = mi.from_hf(self.CFG, self._rows(), "test", 1)
        self.assertEqual(shape["kv"]["v"], 1 * 2 * (128 + 128) * 2)
        self.assertEqual(shape["kv"]["tag"], "READ")

    def test_every_tensor_has_a_class(self):
        rows, shape = mi.from_hf(self.CFG, self._rows(), "test", 1)
        g = mi.summarise(rows, shape, "test")["intake"]["gib_by_class"]
        self.assertNotIn("other", g)
        for c in ("embedding", "linear_attention", "router", "shared_expert", "attention", "output"):
            self.assertIn(c, g)


class ErgoStackedExperts(unittest.TestCase):
    """Amazon Ergo (12-01): MXFP4 experts stacked [E, out, in bytes] under feed_forward.up_proj / down_proj (+ _scale),
    shared experts as feed_forward.shared_up_proj, every 4th layer global with a 512-token local window on the rest.
    Before: 0 GiB of experts (535 GiB read as dense) and KV counted 64 global layers."""

    CFG = {"architectures": ["ErgoForCausalLM"], "model_type": "ergo", "num_hidden_layers": 8, "hidden_size": 8192,
           "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 4096, "num_attention_heads": 64,
           "num_key_value_heads": 8, "head_dim": 128, "global_attention_every_n_layers": 4, "local_attention_window": 512}

    def _rows(self):
        return [["layers.1.feed_forward.up_proj", [256, 4096, 4096], "U8", 4294967296],
                ["layers.1.feed_forward.up_proj_scale", [256, 4096, 256], "U8", 268435456],
                ["layers.1.feed_forward.down_proj", [256, 8192, 2048], "U8", 4294967296],
                ["layers.1.feed_forward.gate_kernel", [8192, 256], "BF16", 4194304],
                ["layers.1.feed_forward.shared_up_proj", [8192, 8192], "BF16", 134217728],
                ["layers.1.feed_forward.expert_output_norm.scale", [256, 8192], "F32", 8388608],
                ["layers.1.attention.wqkv.weight", [10240, 8192], "BF16", 167772160]]

    def test_stacked_tensors_are_experts(self):
        rows, shape = mi.from_hf(self.CFG, self._rows(), "test", 1)
        out = mi.summarise(rows, shape, "test")
        g = out["intake"]["gib_by_class"]
        self.assertAlmostEqual(out["intake"]["experts_gib"], (2 * 4294967296 + 268435456) / 2 ** 30, places=3)
        self.assertIn("shared_expert", g)
        self.assertIn("router", g)
        self.assertEqual(out["P"], 2 * 8192 * 4096)    # up and down: no gate tensor

    def test_only_every_fourth_layer_grows(self):
        _, shape = mi.from_hf(self.CFG, self._rows(), "test", 1)
        kv = shape["kv"]
        self.assertEqual((kv["global_layers"], kv["sliding_layers"]), (2, 6))
        self.assertEqual(kv["v"], 2 * 8 * 256 * 2)
        self.assertEqual(kv["fixed"], 6 * 8 * 256 * 2 * 512)

    def test_a_2d_tensor_with_E_rows_is_not_an_expert(self):
        self.assertIsNone(mi.stacked_expert("layers.1.feed_forward.expert_output_norm.scale", [256, 8192], 256))


class SlidingLayersFromLayerTypes(unittest.TestCase):
    """Muse Glimmer 1.5 (12-10): layer_types 13 full / 39 sliding (window 2048). The growing part was already right; the
    fixed window cache was dropped. A sliding layer with no window in the config keeps the old count."""

    CFG = {"text_config": {"num_hidden_layers": 4, "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
                           "sliding_window": 2048, "num_key_value_heads": 2, "head_dim": 128, "num_attention_heads": 32,
                           "hidden_size": 6656}}

    def test_fixed_part_is_the_window(self):
        _, shape = mi.from_hf(self.CFG, [], "test", 1)
        self.assertEqual(shape["kv"]["v"], 1 * 2 * 256 * 2)
        self.assertEqual(shape["kv"]["fixed"], 3 * 2 * 256 * 2 * 2048)

    def test_no_window_keeps_the_full_layers_only(self):
        cfg = {"text_config": dict(self.CFG["text_config"], sliding_window=None)}
        _, shape = mi.from_hf(cfg, [], "test", 1)
        self.assertEqual((shape["kv"]["v"], shape["kv"]["fixed"]), (1 * 2 * 256 * 2, 0))


class SlidingLayersFromAConfigPattern(unittest.TestCase):
    """Gemma 3 27B (google/gemma-3-27b-it config.json, read 12-20 through the unsloth mirror at 7a5a3053): text_config
    sliding_window 1024 and sliding_window_pattern 6, no layer_types. from_hf counted all 62 layers as growing (507,904 B a
    token); every 6th layer is global (10 of 62), the other 52 hold a 1024 window."""

    CFG = {"text_config": {"num_hidden_layers": 62, "sliding_window": 1024, "sliding_window_pattern": 6, "num_key_value_heads": 16,
                           "head_dim": 128, "num_attention_heads": 32, "hidden_size": 5376}}

    def test_every_sixth_layer_grows(self):
        _, shape = mi.from_hf(self.CFG, [], "test", 1)
        kv = shape["kv"]
        self.assertEqual((kv["global_layers"], kv["sliding_layers"]), (10, 52))
        self.assertEqual((kv["v"], kv["fixed"]), (10 * 16 * 256 * 2, 52 * 16 * 256 * 2 * 1024))

    def test_a_pattern_without_a_window_counts_every_layer(self):
        cfg = {"text_config": dict(self.CFG["text_config"], sliding_window=None)}
        _, shape = mi.from_hf(cfg, [], "test", 1)
        self.assertEqual((shape["kv"]["v"], shape["kv"]["fixed"]), (62 * 16 * 256 * 2, 0))


class NextTokenLayerAfterTheStack(unittest.TestCase):
    """GLM-5.1 (zai-org/GLM-5.1@26e1bd6e, header read 12-20): num_hidden_layers 78, num_nextn_predict_layers 1, and
    model.layers.78 (eh_proj, enorm, its own 256 experts) is the next-token layer. from_hf named no mtp_from, so layer 78
    was a 76th MoE layer (L 76, its 18 GiB of experts routed) and mtp.in_this_source false."""

    CFG = {"architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 1,
           "num_nextn_predict_layers": 1, "n_routed_experts": 4, "num_experts_per_tok": 2, "hidden_size": 64, "moe_intermediate_size": 32,
           "num_attention_heads": 4, "num_key_value_heads": 4, "kv_lora_rank": 16, "qk_rope_head_dim": 8}

    def _rows(self):
        rows = [["model.layers.0.mlp.gate_proj.weight", [128, 64], "BF16", 16384]]
        for ly in (1, 2, 3, 4):
            rows += [["model.layers.%d.mlp.experts.%d.%s.weight" % (ly, e, p), [32, 64], "BF16", 4096] for e in range(4) for p in ("gate_proj", "up_proj", "down_proj")]
        return rows + [["model.layers.4.eh_proj.weight", [64, 128], "BF16", 16384]]

    def test_the_layer_after_the_stack_is_the_mtp(self):
        rows, shape = mi.from_hf(self.CFG, self._rows(), "test", 1)
        out = mi.summarise(rows, shape, "test")
        self.assertEqual(out["layer_ids"], [1, 2, 3])
        self.assertEqual(out["mtp"]["v"]["in_this_source"], True)
        self.assertEqual(out["intake"]["bytes_by_class"]["mtp"]["BF16"], 12 * 4096 + 16384)

    def test_no_nextn_layers_keeps_every_layer(self):
        cfg = dict(self.CFG, num_nextn_predict_layers=0)
        rows, shape = mi.from_hf(cfg, self._rows()[:-1], "test", 1)
        self.assertEqual(mi.summarise(rows, shape, "test")["layer_ids"], [1, 2, 3, 4])


class DrafterInsideTheShards(unittest.TestCase):
    """MiniMax-M3.1-Flash@ce7f4df8: 20 language_model.model.dspark.* tensors (its DSpark drafter) sat unclassified, so the
    intake counted them dense, read every token. They are a drafter's, like an MTP head."""

    def test_dspark_tensors_are_the_drafter(self):
        self.assertEqual(mi.classify("language_model.model.dspark.fc.weight"), "mtp")
        self.assertEqual(mi.classify("model.layers.3.self_attn.q_proj.weight"), "attention")


class SlidingLayersFromTheGgufPattern(unittest.TestCase):
    """(d) Muse Glimmer 1.5 INT4 Q4_K GGUF (meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6, header read 12-19):
    attention.sliding_window 2048 and sliding_window_pattern true on 39 of 52 layers. from_gguf counted all 52 as
    growing (53,248 B a token, ESTIMATE, 'NOT applied: sliding window'); config.json of the release says 13 global."""

    KV = {"general.architecture": "muse-glimmer", "muse-glimmer.block_count": 52, "muse-glimmer.embedding_length": 6656,
          "muse-glimmer.attention.head_count": 32, "muse-glimmer.attention.head_count_kv": 2, "muse-glimmer.attention.key_length": 128,
          "muse-glimmer.attention.value_length": 128, "muse-glimmer.attention.sliding_window": 2048,
          "muse-glimmer.attention.sliding_window_pattern": [True, True, True, False] * 13, "general.name": "Muse Glimmer 1.5 30B INT4 (Q4_K)"}

    def _hdr(self, **kv):
        return {"kv": dict(self.KV, **kv), "tensors": [["token_embd.weight", [6656, 202048], 12, 756467712]],
                "files": [["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 15686273440, 731]]}

    def test_the_windowed_layers_hold_a_window(self):
        _, shape = mi.from_gguf(self._hdr(), "test")
        kv = shape["kv"]
        self.assertEqual((kv["v"], kv["fixed"], kv["tag"]), (13 * 2 * 256 * 2, 39 * 2 * 256 * 2 * 2048, "READ"))
        self.assertEqual((kv["global_layers"], kv["sliding_layers"]), (13, 39))

    def test_a_number_pattern_is_every_nth_global(self):
        self.assertEqual(mi.swa_layers(4, 2048, 52), mi.swa_layers([True, True, True, False] * 13, 2048, 52))
        self.assertEqual(mi.swa_layers(True, 2048, 4), [])

    def test_a_window_without_a_pattern_stays_an_estimate(self):
        kv = dict(self.KV)
        del kv["muse-glimmer.attention.sliding_window_pattern"]
        _, shape = mi.from_gguf({"kv": kv, "tensors": [], "files": []}, "test")
        self.assertEqual((shape["kv"]["v"], shape["kv"]["tag"]), (52 * 2 * 256 * 2, "ESTIMATE"))


if __name__ == "__main__":
    unittest.main()