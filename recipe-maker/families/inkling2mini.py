"""Planner family inkling2mini: Thinking Machines' Inkling 2 Mini (GGUF arch inkling2_loop), the IQ4_NL pack we serve.

Loaded by build.py (families/*.py, run in the build namespace after the built-in models): every name below that is not
defined here (n, R, E, M, models, types, hdr_summary, synth_heat, ...) is a build.py global.

Shapes and bytes are READ from the GGUF header (src/hdr-inkling2mini.json, range-read with probe/model_intake.py); the KV
and compute-buffer figures are MEASURED on snoopy (homelab inkling2mini-screen-snoopy-2026-11-21). The planner prices one
pass over L layers a token; Inkling loops its middle layers (6-17 three times: 48 visits over 24 physical layers) and runs
5:1 sliding-window attention, so its speed and KV terms are not priced: the entry carries unmodelled_why and every
prediction for it is UNMODELLED. The entry exists so recipes and ledger rows of the model validate (box, model, engine)
and its storage, VRAM parts and run history sit beside the other models."""

INK_SRC = ('HF GGUF header ggml-org/Inkling-2-Mini-GGUF@e8a2cecf0e78914f07cc27b9be711a9b2c7561d9 Inkling-2-Mini-IQ4_NL.gguf '
           '(17,627,940,768 B; range read 2026-11-23 with probe/model_intake.py --hf --hf-file; dump src/hdr-inkling2mini.json)')
INK_SCREEN = 'lab notes'
INK_HDR = os.path.join(SRC, 'hdr-inkling2mini.json')
_igs = importlib.util.spec_from_file_location('fitviz_gguf', os.path.join(HERE, 'probe', 'gguf.py'))
GG = importlib.util.module_from_spec(_igs)
_igs.loader.exec_module(GG)
_inkh = json.load(open(INK_HDR))
inkkv = _inkh['kv']
ig = lambda k: inkkv['inkling2_loop.' + k]
INK_L = ig('block_count')
INK_P = 3 * ig('embedding_length') * ig('expert_feed_forward_length')
INK_LOOP = (ig('loop.start'), ig('loop.end'), ig('loop.count'))                 # layers [start, end) repeat count times
INK_VISITS = INK_L + (INK_LOOP[2] - 1) * (INK_LOOP[1] - INK_LOOP[0])
INK_SWA = ig('attention.sliding_window_pattern')
INK_GLOBAL = [i for i, s in enumerate(INK_SWA) if not s]
_, inkex, inkdense, inklookup, _ = hdr_summary(INK_HDR, ('token_embd',), -1)      # no nextn block
INK_DOWN = {int(t[0].split('.')[1]): GG.type_name(t[2]) for t in _inkh['tensors'] if re.fullmatch(r'blk\.\d+\.ffn_down_exps\.weight', t[0])}
_inkne = [t for t in _inkh['tensors'] if not ('_exps' in t[0] or t[0].startswith('token_embd'))]
INK_DENSE_BPW = sum(t[3] for t in _inkne) * 8 / sum(math.prod(t[1]) for t in _inkne)
_ink_dense_params = sum(math.prod(t[1]) for t in _inkne)
_ink_exp_params = INK_L * ig('expert_count') * INK_P
INK_TOTAL_B = (_ink_dense_params + _ink_exp_params + sum(math.prod(t[1]) for t in _inkh['tensors'] if t[0].startswith('token_embd'))) / 1e9
INK_ACTIVE_B = (_ink_dense_params + INK_VISITS * ig('expert_used_count') * INK_P) / 1e9   # expert weights counted once a visit
INK_BPW = inkex * GiB * 8 / _ink_exp_params

# the pack's expert store: IQ4_NL on most blocks, Q8_0 on the rest (read per block from ffn_down_exps)
INK_TY = 'iq4nl_q8_ink'
types[INK_TY] = T(round(INK_BPW, 4), R, INK_SRC + ': routed gate_up + down bytes / (%d x %d x %d) weights' % (INK_L, ig('expert_count'), INK_P),
                  0.80, E, 'ESTIMATE: as iq4_nl (no smoke row)', None, None, engines=('llamacpp', 'sycl'),
                  note='Inkling 2 Mini IQ4_NL pack as shipped: experts IQ4_NL on blocks %s, Q8_0 on %s' % (
                      sorted(l for l, x in INK_DOWN.items() if x == 'iq4_nl'), sorted(l for l, x in INK_DOWN.items() if x == 'q8_0')))
for q, t in types.items():
    t['kld']['inkling2mini'] = n(None, E, 'not measured: no KL run of Inkling 2 Mini on our gate')

INK_KV_MIB = 1024.00 + 240.00 + 3.66          # f16 at -c 32768: 8 global visits + 40 SWA visits (1,536 cells) + recurrent state
INK_CB512_MIB = 3356.22                        # compute buffer at -c 32768 -b 512 -ub 512
_ink_kv = round((INK_KV_MIB + INK_CB512_MIB) / 1024, 3)
models['inkling2mini'] = {
    'name': 'Inkling 2 Mini (Thinking Machines, looped MoE)', 'short': 'Inkling-2-Mini', 'host_borrow': 'glm',
    'host_borrow_src': 'ESTIMATE: no planner host fit for Inkling; GLM host analog as for Ornith (never used for a number: predictions are UNMODELLED)',
    'L': INK_L, 'E': ig('expert_count'), 'k': ig('expert_used_count'), 'P': INK_P,
    'P_src': INK_SRC + ': ffn_gate_up_exps + ffn_down_exps, 3 x hidden %d x expert width %d' % (ig('embedding_length'), ig('expert_feed_forward_length')),
    'show': True,
    'params_b': n({'total': round(INK_TOTAL_B, 2), 'active_per_token': round(INK_ACTIVE_B, 2)}, R,
                  INK_SRC + ': total = every tensor; active = non-expert tensors + %d visits x %d experts x P (a looped layer\'s experts counted on each visit). '
                  'The homelab READMEs disagree on the label (26.4B / 5.4B in %s:9; 31B / 3.06B in inkling2mini-b70-coding-screen-2026-11-22/README.md:14); this is the header\'s count' % (INK_VISITS, ig('expert_used_count'), INK_SCREEN)),
    'loop': n({'start': INK_LOOP[0], 'end': INK_LOOP[1], 'count': INK_LOOP[2], 'visits': INK_VISITS}, R,
              INK_SRC + ': inkling2_loop.loop.start / end / count; the engine expands %d + (%d - 1) x %d = %d logical layers (%s:14)' % (INK_L, INK_LOOP[2], INK_LOOP[1] - INK_LOOP[0], INK_VISITS, INK_SCREEN)),
    'attention': n({'sliding_window': ig('attention.sliding_window'), 'global_layers': INK_GLOBAL, 'sliding_layers': INK_L - len(INK_GLOBAL),
                    'kv_heads': ig('attention.head_count_kv')[0], 'head_dim': ig('attention.key_length')}, R,
                   INK_SRC + ': attention.sliding_window and sliding_window_pattern (5 sliding : 1 global)'),
    'dense_gib': n(round(inkdense, 3), R, INK_SRC + ': non-expert tensors without token_embd (attention, loop control, router, output; q8_0 / f32)'),
    'dense_bpw': n(round(INK_DENSE_BPW, 3), R, INK_SRC + ': mean bits per weight of those tensors'),
    'dense_gib_by_type': {INK_TY: n(round(inkdense, 3), R, INK_SRC + ': the shipped pack keeps these non-expert bytes')},
    'base_type': INK_TY, 'types_only': [INK_TY], 'kld_family': 'inkling2mini',
    'experts_gib': n(round(inkex, 3), R, INK_SRC + ': routed experts of blocks 0-%d, mean %.3f bpw' % (INK_L - 1, INK_BPW)),
    'store_layers': {'v': {q + '_down': sorted(l for l, x in INK_DOWN.items() if x == q) for q in sorted(set(INK_DOWN.values()))}, 'tag': R, 'src': INK_SRC + ': ffn_down_exps type per block'},
    'lookups': [{'label': 'token_embd (lookup)', 'gib': n(round(inklookup, 3), R, INK_SRC), 'cls': 'token_embd', 'on_file': False}],
    'kv_gib': n(_ink_kv, E, 'ESTIMATE: the -ub 512 figure (%s); the -ub 4096 compute buffer is not measured (at -c 65536 -b 2048 llama.cpp asked 6,524.22 MiB and OOMed, same README)' % INK_SCREEN),
    'kv_gib_ub512': n(_ink_kv, M, '%s:52 (llama.cpp CUDA, -lv 4): f16 KV at -c 32768 = 1,024.00 MiB (8 global visits) + 240.00 MiB (40 SWA visits, 1,536 cells) + 3.66 MiB recurrent state, compute buffer 3,356.22 MiB at -b 512 -ub 512' % INK_SCREEN),
    'kv_bytes_per_token': n(32768, M, '%s:16: f16 marginal 32,768 B/token a slot (q8_0 17,408), plus 240 MiB SWA and 3.66 MiB state fixed' % INK_SCREEN),
    'unmodelled_why': ('Inkling 2 Mini loops layers %d-%d %d times (%d visits over %d physical layers) with 5:1 sliding-window attention: '
                       'the planner prices one pass over L layers a token, so no decode, prefill or KV term is priced for it' % (INK_LOOP[0], INK_LOOP[1] - 1, INK_LOOP[2], INK_VISITS, INK_L)),
    'quality_note': 'planted-defect coding screen 5/5 on one B70 (llama.cpp SYCL, homelab inkling2mini-b70-coding-screen-2026-11-22) and r1-screen-repeat PASS on snoopy; no KL on our gate',
    'tensor_names': ['blk.{L}.ffn_down_exps.weight', 'blk.{L}.ffn_gate_up_exps.weight'],
    'layer_ids': list(range(INK_L)),
    'heat': {'floor': common_heat_floor, 'anchor_score': 'glm_shape', 'anchor_sel': 'glm_shape', 'plan_default': 'glm_shape', 'score_default': 'glm_shape',
             'sets': {'glm_shape': {'label': 'synthetic GLM-shaped routing, not Inkling counts', 'tag': E, 'src': 'ESTIMATE: Inkling routing unmeasured',
                                    'layers': synth_heat(INK_L, ig('expert_count'), seed=26)}}},
}
FAMILY_QUALITY['inkling2mini'] = {'engines': [], 'tag': 'UNKNOWN', 'unmeasured': True,
    'note': 'Inkling 2 Mini: planted-defect screens pass (5/5 on a B70); no KL on our gate, no agent eval in the planner; speed UNMODELLED (looped layers)'}
