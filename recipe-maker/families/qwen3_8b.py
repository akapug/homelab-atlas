"""Planner family qwen3_8b: Qwen3-8B (dense), the Memorilla base, ledger-only.

Loaded by build.py (families/*.py, run in the build namespace): ledger_model, n, R, HERE are build.py globals.

What we hold is its pinned intake data/models/qwen3_8b.json (probe/model_intake.py: HF Qwen/Qwen3-8B config.json + the
safetensors headers, READ); the intake overlay later in build.py lays the rest of that file over this entry. A dense model has
no MoE planner term, so every prediction is UNMODELLED."""

_q8 = json.load(open(os.path.join(HERE, 'data', 'models', 'qwen3_8b.json')))
ledger_model(
    'qwen3_8b', 'Qwen3-8B (dense; the Memorilla base)', 'Qwen3-8B',
    'Qwen3-8B is dense (36 attention layers): the planner prices routed experts and has no term for a dense model; the dense path '
    '(model.js predictDense) prices harvest specs, not ledger recipes',
    {k: _q8[k] for k in ('layers', 'kv_bytes_per_token', 'hidden')},
    'Memorilla latent-memory screen on its float16 base (homelab memorilla-screen-2026-11-17); no KL on our gate')
