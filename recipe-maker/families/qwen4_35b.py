"""Planner family qwen4_35b: Qwen4-35B-A3B (qwen4exp: Gated DeltaNet + Qwen Sparse Attention, 256 experts top-8,
hyper-connections, 20B n-gram embedding, 1 MTP layer), ledger-only.

Loaded by build.py (families/*.py, run in the build namespace): ledger_model, n, R are build.py globals.

What we hold: the unsloth UD-IQ4_XS GGUF tensor table read by homelab
b70-rig/bench/results/qwen4-35b-a3b-3090ti-1204/active_bytes.py (out/active_bytes.json) and the Qwen config.json the
README quotes. The MoE planner has no term for QSA's indexer, the 4-branch hyper-connection residual or the n-gram table,
so every planner prediction is UNMODELLED until a family entry prices them. The roofline prices its decode from the GGUF
header (data/models/qwen4_35b.json overlays this entry; data/roofline.json models.qwen4_35b, engines strata_q4_*)."""

_q4 = 'lab notes'
_q4b = 'lab notes'
ledger_model(
    'qwen4_35b', 'Qwen4-35B-A3B (qwen4exp: Gated DeltaNet + sparse attention MoE)', 'Qwen4-35B-A3B',
    'Qwen4-35B-A3B carries terms the planner does not price: the Qwen Sparse Attention indexer (budget 2,048), a 4-branch '
    'hyper-connection residual (rank 256) and a 20B n-gram table read by lookup from host RAM',
    {'layers': n({'main': 40, 'gated_deltanet': 30, 'sparse_attention': 10, 'mtp': 1}, R, _q4 + ' (Verified facts: config.json layer_types)'),
     'experts': n({'count': 256, 'used': 8, 'shared': 1, 'width': 512}, R, _q4 + ' (config.json num_experts / num_experts_per_tok / moe_intermediate_size)'),
     'params_b': n({'total': 35.0, 'active_per_token': 3.0, 'ngram_embedding': 20.0, 'mtp': 2.0}, R, _q4 + ' (model card)'),
     'kv_bytes_per_token': n(20480, R, '10 sparse-attention layers x 2 KV heads x 256 x K+V x 2 B (fp16); GDN state fixed at ~63 MB a sequence (' + _q4 + ')'),
     'read_gb_per_token': n({'UD-IQ4_XS': 2.659}, R, _q4b + ' (routed x 8/256 + shared + rest of blocks + output head)'),
     'files': n([{'quant': 'UD-IQ4_XS (unsloth/Qwen4-35B-A3B-GGUF@85a51187)', 'gib': 29.83, 'trunk_gib': 18.54, 'ple_table_gib': 10.73}], R, _q4b)},
    'LiveCodeBench hard 40: 23/40 at the card config (effort high, no thinking budget, ~261K output room; homelab '
    'b70-rig/bench/results/qwen4-card-config-1205/README.md:27); 11/40 with Strata\'s 24,576 thinking budget (' + _q4 + '); '
    'best known settings per use and card: data/cards/qwen4-35b.json best_known; no KL on our gate')
