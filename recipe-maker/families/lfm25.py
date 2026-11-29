"""Planner family lfm25: LiquidAI LFM2.5-24B-A2B (short-convolution + GQA hybrid MoE), ledger-only.

Loaded by build.py (families/*.py, run in the build namespace): ledger_model, n, R, M are build.py globals.

What we hold is the screen README (lab notes:41-48), read
from LiquidAI's GGUF headers there: the layer plan, the expert count and width, top-k and the bytes a token. The header
itself is not in this repo (no src/hdr-lfm25.json: hidden size and bytes by block are missing), and the planner has no term
for the 30 double-gated short-convolution blocks: every prediction is UNMODELLED."""

_lf = 'lab notes'
ledger_model(
    'lfm25', 'LFM2.5-24B-A2B (LiquidAI, short-convolution + GQA MoE)', 'LFM2.5-24B-A2B',
    'LFM2.5-24B-A2B has no GGUF header in this repo (no src/hdr-lfm25.json: hidden size and bytes per block missing) and 30 of its '
    '40 layers are double-gated short-convolution blocks, which no planner term prices',
    {'layers': n({'main': 40, 'short_conv': 30, 'gqa_attention': 10, 'dense_ffn': 2, 'moe': 38}, R,
                 _lf + ':41-42 (lfm2moe: 30 short-convolution + 10 GQA blocks with 32 query and 8 KV heads; 2 dense FFN layers then 38 MoE)'),
     'experts': n({'count': 64, 'used': 4, 'width': 1536}, R, _lf + ':42'),
     'params_b': n({'total': 24.0, 'active_per_token': 2.45}, R, _lf + ':10'),
     'read_gb_per_token': n({'Q4_K_M': 1.54, 'Q5_K_M': 1.78, 'Q6_K': 2.03}, R, _lf + ':47-48 (from LiquidAI\'s GGUF headers)'),
     'files': n([{'quant': 'Q4_K_M (LiquidAI/LFM2.5-24B-A2B-GGUF)', 'gib': 13.52}], R, _lf + ':47')},
    'planted-defect screen 0 of 4 PASS (homelab lfm25-harness-adapters-2026-11-19); no KL on our gate')
