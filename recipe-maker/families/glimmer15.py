"""Register the Glimmer ledger rows without assigning the dense model a MoE rate."""

_glimmer = json.loads(Path(HERE, 'data', 'models', 'glimmer15.json').read_text())
ledger_model(
    'glimmer15', 'Meta Muse Glimmer 1.5 30B', 'Glimmer 1.5',
    'Glimmer 1.5 is dense. The routed-expert planner does not price its plain or DFlash-2 ledger recipes.',
    {k: _glimmer[k] for k in ('layers', 'kv_bytes_per_token', 'hidden')},
    'Plain and DFlash-2 task results are not a KL measurement.')
