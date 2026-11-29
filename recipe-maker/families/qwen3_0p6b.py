"""Planner family qwen3_0p6b: Qwen3-0.6B (dense), the 2 MiB page probe's small CPU model, ledger-only.

Loaded by build.py (families/*.py, run in the build namespace): ledger_model, n, R, HERE are build.py globals.

What we hold is its pinned intake data/models/qwen3_0p6b.json (probe/model_intake.py: HF Qwen/Qwen3-0.6B config.json + the
safetensors header, READ); the intake overlay later in build.py lays the rest of that file over this entry. A dense model has
no MoE planner term, so every prediction is UNMODELLED. Its ledger rows (droopy and lassie llama.cpp CPU, 2 MiB pages vs
4 KiB vs mmap, homelab cpu-hugepages-q8-2026-11-26) were recorded against the intake alone and failed the planner check
until this entry existed."""

_q06 = json.load(open(os.path.join(HERE, 'data', 'models', 'qwen3_0p6b.json')))
ledger_model(
    'qwen3_0p6b', 'Qwen3-0.6B (dense; the 2 MiB page probe model)', 'Qwen3-0.6B',
    'Qwen3-0.6B is dense: the planner prices routed experts and has no term for a dense model; the dense path '
    '(model.js predictDense) prices harvest specs, not ledger recipes',
    {k: _q06[k] for k in ('layers', 'kv_bytes_per_token', 'hidden')},
    'a page-size probe on CPU weights (homelab cpu-hugepages-q8-2026-11-26); no KL on our gate')
