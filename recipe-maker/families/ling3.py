"""Planner family ling3: inclusionAI Ling-3.0-flash (hybrid KDA:MLA MoE), ledger-only.

Loaded by build.py (families/*.py, run in the build namespace): ledger_model, n, R, E are build.py globals.

What we hold is the screen README (lab notes): the model card's totals
and the IQ3_XXS file size. No GGUF header of it is in this repo (no src/hdr-ling3.json), so the expert width, top-k and bytes
by block are missing, and the planner has no term for KDA linear attention or MLA: every prediction is UNMODELLED."""

_l3 = 'lab notes'
ledger_model(
    'ling3', 'Ling-3.0-flash (inclusionAI, hybrid KDA:MLA MoE)', 'Ling-3.0-flash',
    'Ling-3.0-flash has no GGUF header in this repo (no src/hdr-ling3.json: expert width, top-k and bytes per block missing) and '
    'mixes KDA linear attention with MLA 5:1, which no planner term prices',
    {'params_b': n({'total': 124, 'active_per_token': 5.1}, R, _l3 + ':8 (the model card: 124B total / 5.1B active)'),
     'experts': n(512, R, _l3 + ':8 (512 experts, MTP bundled)'),
     'attention': n('hybrid KDA : MLA 5:1', R, _l3 + ':8'),
     'layers': n(42, E, 'ESTIMATE: -ncmoe 28 left the experts of layers 28-41 on the card (%s:39); the header is not read here' % _l3),
     'files': n([{'quant': 'IQ3_XXS (bloomer010/Ling-3.0-flash-GGUF, imatrix)', 'gb': 51.2}], R, _l3 + ':38')},
    'planted-defect screen 1 of 5 PASS, below the 4 of 5 bar (homelab ling3-screen-2026-11-16); no KL on our gate')
