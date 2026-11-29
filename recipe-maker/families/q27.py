"""Planner family q27: Qwen3.8-27B (dense hybrid: Gated DeltaNet + full attention), ledger-only.

Loaded by build.py (families/*.py, run in the build namespace): ledger_model, n, R, E and HERE are build.py globals.

What we hold: the per-layer bytes of four GGUF files of it (data/dense-cal.json points, READ from their GGUF headers):
48 Gated DeltaNet layers and 16 full-attention layers with a 4,096 B/token f16 KV a layer. The MoE planner has no term for a
dense model, so every prediction is UNMODELLED; the dense path (src/model.js predictDense, calibrated on these points) prices
a harvest spec, not a ledger recipe. Ledger rows: vLLM CUDA (3090 Ti), trellis-serve exl3xpu on a B70 (engine vllm) and
llama.cpp (3090 Ti, RTX 6000)."""

_q27_cal = json.load(open(os.path.join(HERE, 'data', 'dense-cal.json')))['points']
_q27 = {p['id']: p for p in _q27_cal}['sycl-qwen27-udq4kxl-e4077b9-d1k5']
_q27_src = 'data/dense-cal.json point %s: %s' % (_q27['id'], _q27['src'])
_q27_files = [{'quant': p['model'], 'point': p['id']} for p in _q27_cal if p.get('model', '').startswith('Qwen3.8-27B')]
ledger_model(
    'q27', 'Qwen3.8-27B (dense, Gated DeltaNet + full attention)', 'Qwen3.8-27B',
    'Qwen3.8-27B is dense (48 Gated DeltaNet + 16 full-attention layers): the planner prices routed experts and has no term '
    'for a dense model; the dense path (model.js predictDense, data/dense-cal.json) prices harvest specs, not ledger recipes',
    {'layers': n({'linear_attention': _q27['layers']['linear']['n'], 'full_attention': _q27['layers']['full']['n']}, R, _q27_src),
     'kv_bytes_per_token': n(_q27['layers']['full']['n'] * _q27['kv']['f16_bytes_per_token'], R,
                             '%d full-attention layers x %d B/token f16 (%s); the Gated DeltaNet state is fixed, not per token' % (
                                 _q27['layers']['full']['n'], _q27['kv']['f16_bytes_per_token'], _q27_src)),
     'params_b': n({'total': 27}, E, 'ESTIMATE: the model name (27B); no config.json read here'),
     'files': n(_q27_files, R, 'the Qwen3.8-27B GGUF files whose header bytes data/dense-cal.json holds')},
    'screen PASS (10-21) and 22 of 24 battery, weak on real work (path family q27); no KL on our gate')
