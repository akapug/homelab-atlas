"""Planner family bonsai: PrismML Ternary Bonsai 2 27B (bonsai2) and 2.5 27B (bonsai25), ledger-only.

Loaded by build.py (families/*.py, run in the build namespace): ledger_model, n, R, E and HERE are build.py globals.

Both are ternary requantizations of Qwen3.8-27B (48 Gated DeltaNet + 16 full-attention layers). What we hold: the per-layer
bytes of the Bonsai 2 PTQ1_0 and PQ2_0 files (data/dense-cal.json, READ from prism-ml/Ternary-Bonsai-2-27B-gguf) and the
Bonsai 2.5 PTQ1_0-mtp file size (lab notes:13). A dense model
has no MoE planner term, and PTQ1_0 / PQ2_0 run only in PrismML builds, so every prediction is UNMODELLED."""

_bpts = {p['id']: p for p in json.load(open(os.path.join(HERE, 'data', 'dense-cal.json')))['points']}
_bon = _bpts['sycl-bonsai-ptq10-prism-a278']
_bon_src = 'data/dense-cal.json point %s: %s' % (_bon['id'], _bon['src'])
_bon_why = ('Ternary Bonsai is a dense Qwen3.8-27B (48 Gated DeltaNet + 16 full-attention layers) in PrismML ternary types (PTQ1_0, PQ2_0): '
            'the planner prices routed experts and has no term for a dense model; the dense path (model.js predictDense, data/dense-cal.json) '
            'prices harvest specs, not ledger recipes')
_bon_layers = n({'linear_attention': _bon['layers']['linear']['n'], 'full_attention': _bon['layers']['full']['n']}, R, _bon_src)
_bon_kv = n(_bon['layers']['full']['n'] * _bon['kv']['f16_bytes_per_token'], R,
            '%d full-attention layers x %d B/token f16 (%s)' % (_bon['layers']['full']['n'], _bon['kv']['f16_bytes_per_token'], _bon_src))
ledger_model(
    'bonsai2', 'Ternary Bonsai 2 27B (PrismML ternary Qwen3.8-27B)', 'Bonsai-2-27B', _bon_why,
    {'layers': _bon_layers, 'kv_bytes_per_token': _bon_kv,
     'files': n([{'quant': _bpts[k]['model'], 'point': k} for k in ('sycl-bonsai-ptq10-prism-a278', 'cuda-turing-bonsai-pq20-prism')], R,
                'the Bonsai 2 GGUF files whose header bytes data/dense-cal.json holds')},
    'offline since 10-03 (worst performer in use, path family bonsai); no KL on our gate')
ledger_model(
    'bonsai25', 'Ternary Bonsai 2.5 27B (PrismML ternary Qwen3.8-27B, MTP head)', 'Bonsai-2.5-27B', _bon_why,
    {'layers': n(_bon_layers['v'], E, 'ESTIMATE: the Bonsai 2 layout (%s); the 2.5 header is not read here, and its -mtp file adds an MTP block' % _bon_src),
     'kv_bytes_per_token': n(_bon_kv['v'], E, 'ESTIMATE: as Bonsai 2 (%s)' % _bon_kv['src']),
     'files': n([{'quant': 'PTQ1_0-mtp (prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf)', 'bytes': 6232818944}], R,
                'lab notes:13')},
    'pi agent eval on one B70 (homelab bonsai-25-27b-b70-2026-11-25); no KL on our gate')
