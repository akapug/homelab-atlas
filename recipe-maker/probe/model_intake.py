#!/usr/bin/env python3
"""Model intake: read a model's layout and per-tensor-class byte totals from headers only, never the weights.

    model_intake.py PATH.gguf                      local GGUF (first shard of a split file is enough)
    model_intake.py --ssh HOST /path/x.gguf        GGUF on another box (probe/gguf.py runs there on stdin; reads headers)
    model_intake.py --hf ORG/REPO                  Hugging Face repo: config.json (or Mistral's params.json) + safetensors
                                                   headers (HTTP range requests of a few hundred KB per shard)
    model_intake.py --hf ORG/REPO --hf-file X.gguf a GGUF inside a Hugging Face repo (header bytes by range request)
  options: --name KEY (model key), --write data/models/KEY.json, --reference (this file IS the model's reference quant:
           also emit experts_gib / dense_gib under the planner's keys), --diff data.json, --header-out FILE

Emits a model entry in the shape build.py's `models[...]` entries use: L (MoE layers), E, k, P (weights per expert),
layer_ids, tensor_names, plus tagged fields (arch, hidden, expert_ff, n_shared, layers, kv_bytes_per_token, mtp) and
an `intake` block: bytes per tensor class (expert gate/up/down, shared experts, router, attention, linear attention,
embeddings, output, engram / n-gram lookup tables, MTP, vision, norms, other) split by quant type / dtype.
Header values are tagged READ; arithmetic on them that assumes a cache layout is ESTIMATE; what cannot be derived
is UNKNOWN with the reason. Public repos need no token; HF_TOKEN is used if set and never printed.
"""
import argparse
import concurrent.futures
import json
import os
import re
import struct
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf  # noqa: E402

R, E, U = 'READ', 'ESTIMATE', 'UNKNOWN'
GiB = 2 ** 30
HF = 'https://huggingface.co'


def n(v, tag, src):
    return {'v': v, 'tag': tag, 'src': src}


# ---------------------------------------------------------------- tensor classes
# (class, regex) in order; the first match wins. Names are matched after stripping "model." / "language_model." prefixes,
# so GGUF (blk.N.ffn_up_exps) and Hugging Face (layers.N.mlp.experts.M.up_proj) names land in the same classes.
CLASSES = [
    ('vision', r'^(visual|vision|vision_tower|vision_model|aligner|image_|mm\.|v\.|multi_modal_projector|patch_merger|pre_mm_projector)'),
    ('mtp', r'^mtp\.|nextn|(^|\.)mtp_|(^|\.)dspark\.'),   # MiniMax-M3.1: the DSpark drafter ships inside the model's shards
    ('shared_expert', r'shared_expert(?!_gate)|shexp(?!.*gate_inp)|shared_(up|down|gate)_proj'),   # Ergo: feed_forward.shared_up_proj
    ('router', r'shared_expert_gate|ffn_gate_inp|gate_inp_shexp|exp_probs_b|ffn_exps_part|(mlp|ffn|mixer)\.gate\.(weight|bias|e_score)|(mlp|ffn)\.gate\.bias|'
               r'^layers\.\d+\.gate\.weight$|^layers\.\d+\.router_biases$|'   # Mistral consolidated (NemoChonk)
               r'feed_forward\.(gate_kernel|router_bias)'),   # Ergo; nemotron_h routes from mixer.gate
    ('expert_gate_up', r'experts\.gate_up_proj|ffn_gate_up_exps'),
    ('expert_gate', r'ffn_gate_exps|experts\.(\d+\.)?(w1|gate_proj)'),
    ('expert_up', r'ffn_up_exps|experts\.(\d+\.)?(w3|up_proj)'),
    ('expert_down', r'ffn_down_exps|experts\.(\d+\.)?(w2|down_proj)'),
    ('engram_table', r'engram[._]embe?d'),
    ('engram', r'engram'),
    ('ngram_table', r'ngram_embedding|per_layer_token_embd'),
    ('ple', r'(^|\.)ple[._]'),
    ('embedding', r'embed_tokens|token_embd|^embed\.weight|^tok_embeddings|^embeddings\.weight'),   # nemotron_h: backbone.embeddings
    ('output', r'^lm_head|^head\.weight|^output\.weight'),
    ('hyper_connection', r'(^|\.|_)hc_|hyper_connection'),
    ('linear_attention', r'linear_attn|(^|\.)ssm_'),
    ('attention', r'attn|attention|indexer|compressor|mixer\.[qkvo]_proj'),   # nemotron_h attention layers name mixer.q_proj
    ('norm', r'norm'),
]
_CRE = [(c, re.compile(p)) for c, p in CLASSES]
# A LOOKUP class is read a few rows a token, never whole, so it never rides with the dense part (the roofline's bytes read
# every token) and the planner may place it on a slow tier. The token embedding is one: decode reads one row of it a
# token (harvest prices it as "token embedding (lookup, a row a token)"; the hand dense of V4.1, 8.33 GiB, leaves it out).
# FIX (c): the sparsely indexed TABLES (Hy4-flash's engram tables are 59 GiB and read about 6 KB a token) also carry
# lookup_bytes_read_per_token as their own field; the embedding's row a token is priced by its consumers.
TABLES = ('engram_table', 'ngram_table', 'ple')
LOOKUP = TABLES + ('embedding',)  # a few rows read per token: on file or the slowest tier
EXPERT = ('expert_gate', 'expert_up', 'expert_down', 'expert_gate_up')
NOT_DENSE = EXPERT + LOOKUP + ('mtp', 'vision')      # everything else rides with the dense part (GPU first)


def strip(name):
    return re.sub(r'^(model\.|backbone\.)?(language_model\.)?(model\.)?', '', name)   # nemotron_h prefixes backbone.


def layer_of(name):
    m = re.match(r'^(?:blk|layers|h|block)\.(\d+)\.', strip(name))
    return int(m.group(1)) if m else None


def stacked_expert(name, dims, E):
    """an expert class for a tensor that stacks every expert of a layer in its first dim ([E, out, in] storage words)
    under a name no class pattern knows (Ergo: feed_forward.up_proj / down_proj and their _scale blocks), else None"""
    if not E or not isinstance(dims, (list, tuple)) or len(dims) != 3 or dims[0] != E:
        return None
    m = re.search(r'(gate_up|gate|up|down)', strip(name).rsplit('.', 1)[-1])
    return {'gate_up': 'expert_gate_up', 'gate': 'expert_gate', 'up': 'expert_up', 'down': 'expert_down'}[m.group(1)] if m else None


def classify(name, layer=None, mtp_from=None, linear_layers=()):
    s = strip(name)
    if mtp_from is not None and layer is not None and layer >= mtp_from:
        return 'mtp'
    for c, rx in _CRE:
        if rx.search(s):
            if c == 'attention' and layer in linear_layers:
                return 'linear_attention'  # GGUF names a linear-attention layer's projections attn_qkv / attn_gate
            return c
    # a Mamba mixer's own tensors (nemotron_h: mixer.in_proj, conv1d, A_log, D, dt_bias, out_proj) on a linear layer
    if layer in linear_layers and re.search(r'mixer\.|conv1d|A_log|dt_bias|(^|\.)D$', s):
        return 'linear_attention'
    return 'other'


# ---------------------------------------------------------------- sources -> uniform tensor rows [name, dims, type, bytes]
def gguf_rows(hdr):
    return hdr['kv'], [[t[0], t[1], gguf.type_name(t[2]), t[3]] for t in hdr['tensors']]


def gguf_local(path):
    return gguf.read_files([path])


def gguf_ssh(host, path):
    p = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, 'python3', '-', path],
                       input=Path(os.path.join(HERE, 'gguf.py')).read_text(), capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise SystemExit('remote header read failed on %s: %s' % (host, p.stderr.strip()[-400:]))
    return json.loads(p.stdout)


def http(url, rng=None, timeout=60):
    hd = {'User-Agent': 'fit-viz-model-intake'}
    if rng:
        hd['Range'] = 'bytes=%d-%d' % rng
    tok = os.environ.get('HF_TOKEN')
    if tok and urllib.parse.urlparse(url).hostname == 'huggingface.co':
        hd['Authorization'] = 'Bearer ' + tok
    with urllib.request.urlopen(urllib.request.Request(url, headers=hd), timeout=timeout) as r:
        return r.read()


def hf_files(repo, rev='main'):
    out, url = [], '%s/api/models/%s/tree/%s?recursive=1' % (HF, repo, rev)
    while url:
        rq = urllib.request.Request(url, headers={'User-Agent': 'fit-viz-model-intake'})
        with urllib.request.urlopen(rq, timeout=60) as r:
            out += [x for x in json.loads(r.read()) if x.get('type') == 'file']
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get('Link', ''))
            url = m.group(1) if m else None
    return {x['path']: x.get('size') for x in out}


def hf_url(repo, path, rev='main'):
    return '%s/%s/resolve/%s/%s' % (HF, repo, rev, urllib.parse.quote(path))


def safetensors_header(url):
    hl = struct.unpack('<Q', http(url, (0, 7)))[0]
    if hl > 200 << 20:
        raise ValueError('implausible safetensors header length %d at %s' % (hl, url))
    return json.loads(http(url, (8, 8 + hl - 1)))


def hf_safetensors(repo, files, rev='main', workers=8):
    shards = sorted(p for p in files if p.endswith('.safetensors'))
    if not shards:
        raise SystemExit('no .safetensors files in %s' % repo)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for f, h in zip(shards, ex.map(lambda p: safetensors_header(hf_url(repo, p, rev)), shards)):
            for k, v in h.items():
                if k != '__metadata__':
                    rows.append([k, v['shape'], v['dtype'], v['data_offsets'][1] - v['data_offsets'][0], f])
    return rows, len(shards)


def hf_gguf(repo, path, files, rev='main'):
    hs = []
    for p in gguf.shard_paths(path):
        if p not in files:
            raise SystemExit('%s not in %s' % (p, repo))
        url = hf_url(repo, p, rev)
        hs.append((os.path.basename(p), gguf.read_header(lambda off, k, u=url: http(u, (off, off + k - 1)), files[p])))
    return gguf.merge(hs)


# ---------------------------------------------------------------- config helpers
def cfg_get(cfg, *keys, default=None):
    """first key found in the text config, then the top level"""
    for c in (cfg.get('text_config') or {}, cfg.get('language_config') or {}, cfg):
        for k in keys:
            if k in c and c[k] is not None:
                return c[k]
    return default


def kv_get(kv, arch, *keys, default=None):
    for k in keys:
        for full in (arch + '.' + k, k):
            if full in kv:
                return kv[full]
    return default


def per_layer(x):
    """one number from a GGUF key llama.cpp may store per layer (llama-model-loader get_key_or_arr: NemoChonk writes
    expert_feed_forward_length and feed_forward_length as 40-entry arrays, 0 on a sublayer without that block): the
    value the layers that have the block share (the modal non-zero entry), else the scalar as given"""
    if not isinstance(x, list):
        return x
    nz = [y for y in x if y]
    return max(set(nz), key=nz.count) if nz else None


# ---------------------------------------------------------------- summarise
def summarise(rows, shape, src):
    """rows: [name, dims, type, bytes, file]; shape: dict of header/config facts -> model entry"""
    mtp_from = shape.get('mtp_from')
    linear = set(shape.get('linear_layers') or [])
    if not linear:  # GGUF: a layer with ssm_* tensors is a linear-attention layer
        linear = {layer_of(r[0]) for r in rows if re.search(r'(^|\.)ssm_', strip(r[0]))} - {None}
    by_class, layers_exp, unclassified, expert_types = {}, set(), [], {}
    for name, dims, typ, b, *_ in rows:
        ly = layer_of(name)
        c = classify(name, ly, mtp_from, linear)
        if c == 'other':
            c = stacked_expert(name, dims, shape.get('E')) or c
        d = by_class.setdefault(c, {})
        d[typ] = d.get(typ, 0) + b
        if c in EXPERT and ly is not None:
            layers_exp.add(ly)
            expert_types.setdefault(c, {}).setdefault(typ, 0)
            expert_types[c][typ] += b
        if c == 'other' and len(unclassified) < 20:
            unclassified.append(name)
    gib = lambda d: round(sum(d.values()) / GiB, 3)
    total = sum(sum(d.values()) for d in by_class.values())
    main_layers = shape.get('block_count')
    moe = sorted(layers_exp)
    dense_layers = sorted(set(range(main_layers or 0)) - set(moe)) if main_layers else []
    H, F = shape.get('hidden'), shape.get('expert_ff')
    # FIX (a): the expert's WIDTH is not the model's hidden size. A model can have experts 1536 wide inside a 3072
    # model (Hy4-flash does), and assuming F == H doubles the per-expert parameter count. Read the width from the
    # expert tensors' own dims when the rows carry them; fall back to the header's expert_ff only when they do not.
    F_expert, F_src = F, 'header expert_ff'
    if shape.get('gguf'):
        widths = []
        for name, dims, typ, b, *_ in rows:
            if classify(name, layer_of(name), mtp_from, linear) in EXPERT and dims:
                # a gate/up tensor is [width, hidden] or [hidden, width]; the expert width is the dim that is not
                # the hidden size, and for a down tensor it is the dim that IS the width. Take the dim that differs
                # from H when there is one, else the smaller.
                # E is a dim of a stacked [.., .., E] tensor, never a width, and a fused gate_up tensor is 2 x width
                # (Inkling 2 Mini: [2304, 2304, 128], so no dim differs from H). Counting E tied the 24:24 vote and the
                # file's tensor order chose P (ccore's F16 3D-Coder read width 128, its Q4_K_M 1152)
                dd = [d for d in dims if d != shape.get('E')] or list(dims)
                cand = [d for d in dd if H and d != H]
                w = cand[0] if cand else min(dd)
                widths.append(w // 2 if 'gate_up' in name else w)
        if widths:
            F_expert = max(set(widths), key=widths.count)   # the modal width, so one odd tensor cannot move it
            F_src = 'expert tensor dims (%d tensors, modal width %d)' % (len(widths), F_expert)
    out = {'name': shape.get('name')}
    if moe:
        out['L'] = len(moe)
        out['layer_ids'] = moe
    if shape.get('E'):
        out['E'] = shape['E']
    if shape.get('k'):
        out['k'] = shape['k']
    # gate, up, down; a squared-ReLU expert (NemoChonk, nemotron_h, Ergo) has only up and down, which the rows show when
    # the source does not say so (an up tensor and no gate or fused gate_up tensor)
    mats = shape.get('expert_mats') or (2 if 'expert_up' in expert_types and not {'expert_gate', 'expert_gate_up'} & set(expert_types) else 3)
    if H and F_expert:
        out['P'] = mats * H * F_expert
        out['P_src'] = '%s: %d x %s %d x expert width %d (%s)' % (src, mats, shape.get('hidden_name', 'hidden'), H, F_expert, F_src)
    if shape.get('gguf'):
        names = sorted({re.sub(r'^blk\.\d+\.', 'blk.{L}.', r[0]) for r in rows if classify(r[0], layer_of(r[0]), mtp_from, linear) in EXPERT})
        out['tensor_names'] = names
    # FIX (c): the lookup tables' bytes READ a token, as its own field. A table's on-disk size says nothing about what
    # a token costs to read from it; the planner needs the read, not the size. Measured where the source gives a row
    # width and a rows-read count; UNKNOWN otherwise, never assumed.
    lookup_bytes = sum(sum(d.values()) for c, d in by_class.items() if c in TABLES)
    if lookup_bytes:
        rows_read = shape.get('lookup_rows_per_token')
        row_bytes = shape.get('lookup_row_bytes')
        if rows_read and row_bytes:
            out['lookup_bytes_read_per_token'] = n(rows_read * row_bytes, R,
                '%s: %d rows a token x %d B a row' % (src, rows_read, row_bytes))
        else:
            out['lookup_bytes_read_per_token'] = n(None, U,
                '%s: the table is %.3f GiB on disk but the source gives no row width or rows-read count, so the bytes '
                'a token reads are unknown' % (src, lookup_bytes / GiB))
        out['lookup_bytes_on_disk'] = n(lookup_bytes, R, '%s: sum of the lookup-class tensors' % src)
    out['arch'] = n(shape.get('arch'), R, src)
    for k in ('hidden', 'expert_ff', 'n_shared'):
        out[k] = n(shape.get(k), R, src) if shape.get(k) is not None else n(None, U, '%s: not in the header/config' % k)
    out['layers'] = n({'main': main_layers, 'moe': len(moe), 'dense': dense_layers, 'linear_attention': sorted(linear)}, R, src)
    out['kv_bytes_per_token'] = shape.get('kv') or n(None, U, 'no attention shape in the source')
    mtp_bytes = sum(by_class.get('mtp', {}).values())
    out['mtp'] = n({'layers_config': shape.get('mtp_layers'), 'in_this_source': mtp_bytes > 0, 'gib': round(mtp_bytes / GiB, 3)}, R, src)
    if shape.get('draft_note'):
        out['draft_heads'] = n(shape['draft_note'], R, src)
    out['intake'] = {
        'source': src, 'tag': R, 'files': shape.get('files'), 'total_gib': round(total / GiB, 3),
        'gib_by_class': {c: gib(d) for c, d in sorted(by_class.items())},
        'bytes_by_class': {c: dict(sorted(d.items())) for c, d in sorted(by_class.items())},
        'experts_gib': round(sum(sum(by_class.get(c, {}).values()) for c in EXPERT) / GiB, 3),
        'dense_gib': round(sum(sum(d.values()) for c, d in by_class.items() if c not in NOT_DENSE) / GiB, 3),
        'lookup_gib': {c: gib(by_class[c]) for c in LOOKUP if c in by_class},
        'expert_types': {c: {t: round(b / GiB, 3) for t, b in d.items()} for c, d in sorted(expert_types.items())},
        'unclassified': unclassified,
    }
    if moe and out.get('E') and H and F:
        eb = out['intake']['experts_gib'] * GiB
        out['intake']['expert_bpw'] = round(eb * 8 / (len(moe) * out['E'] * mats * H * F), 3)
    return out


def swa_layers(pattern, window, n):
    """the sliding-window layers among the first n by a GGUF sliding_window_pattern: a list (true = a windowed layer) or a
    number N (every Nth layer global, the rest windowed); [] without a window or a pattern. The one reader of the key
    (from_gguf here, harvest dense_gguf_kv and moe_kv_ctx)"""
    if not window or not n:
        return []
    if isinstance(pattern, list):
        return [i for i in range(min(n, len(pattern))) if pattern[i]]
    if type(pattern) is int and pattern > 0:
        return [i for i in range(n) if (i + 1) % pattern]
    return []


def kv_estimate(layers_attn, n_kv, head_dim, v_dim=None, kv_lora=None, rope=None, mods=None, src='',
                sliding_layers=0, sliding_window=None):
    """f16 KV cache bytes per token; standard GQA or MLA. Modifiers (compression, windows) -> ESTIMATE or UNKNOWN.

    The tagged value's v is the bytes that GROW with context, one number a token, as every caller scales it (v x ctx).
    FIX (b): a layer with a SLIDING WINDOW holds a FIXED cache (window x per-layer bytes), not one that grows: Hy4-flash
    has 12 global-attention layers of 42, so counting all 42 overstated its KV 3.5x. The tagged value also carries
      fixed            bytes held whatever the context (the sliding-window layers, window x per-layer bytes)
      global_layers    the layers that grow with context; sliding_layers the ones that hold a window
    so bytes at context C = v x C + fixed.
    """
    scalar = lambda x: x is None or (type(x) is int and x >= 0)
    valid_heads = all(type(x) is int and x >= 0 for x in n_kv) if isinstance(n_kv, list) else scalar(n_kv)
    if type(layers_attn) is not int or layers_attn < 0 or not valid_heads or not all(
            scalar(x) for x in (head_dim, v_dim, kv_lora, rope)):
        return n(None, U, 'KV shape is not non-negative integer metadata; re-read the source header (older dumps may compact per-layer arrays)')
    if sliding_layers and not sliding_window:
        return n(None, U, 'sliding_layers given without sliding_window: the fixed cache size is unknown')
    if sliding_layers and sliding_layers > layers_attn:
        return n(None, U, 'sliding_layers %d exceeds the %d attention layers' % (sliding_layers, layers_attn))
    sliding_layers = sliding_layers or 0
    if isinstance(n_kv, list) and not kv_lora:
        # per-layer KV head counts (hybrid conv/attention GGUFs, e.g. LFM): the array IS the layers, those with 0 heads
        # hold no KV, so its sum already counts every attention layer (never multiply it by the layer count again)
        heads = [x for x in n_kv if x]
        if not heads or not head_dim:
            return n(None, U, 'no KV head shape in the source')
        if sliding_layers:
            return n(None, U, 'per-layer KV head counts with %d sliding-window layers: which layers slide is not in the source' % sliding_layers)
        per_token, fixed, global_layers = sum(heads) * (head_dim + (v_dim or head_dim)) * 2, 0, len(heads)
        how = '%d attention layers (per-layer KV heads, %d total) x (K %d + V %d) x 2 B (f16)' % (len(heads), sum(heads), head_dim, v_dim or head_dim)
    else:
        if kv_lora:
            per_layer = (kv_lora + (rope or 0)) * 2
            each = '(kv_lora_rank %d + rope %d) x 2 B (MLA latent, f16)' % (kv_lora, rope or 0)
        elif n_kv and head_dim:
            per_layer = n_kv * (head_dim + (v_dim or head_dim)) * 2
            each = '%d KV heads x (K %d + V %d) x 2 B (f16)' % (n_kv, head_dim, v_dim or head_dim)
        else:
            return n(None, U, 'no KV head shape in the source')
        global_layers = layers_attn - sliding_layers
        per_token, fixed = global_layers * per_layer, sliding_layers * per_layer * (sliding_window or 0)
        how = ('%d global layers x %s (grows with context) + %d sliding-window layers x %s x window %d (fixed)'
               % (global_layers, each, sliding_layers, each, sliding_window) if sliding_layers else '%d attention layers x %s' % (layers_attn, each))
    out = n(per_token, E, how + '; NOT applied: ' + mods + ' (the engine may store less)') if mods else n(per_token, R, how + ' (' + src + ')')
    out.update(fixed=fixed, global_layers=global_layers, sliding_layers=sliding_layers)
    return out


def from_gguf(hdr, src):
    kv = hdr['kv']
    arch = kv.get('general.architecture', '?')
    g = lambda *k, default=None: kv_get(kv, arch, *k, default=default)
    L = g('block_count')
    nextn = g('nextn_predict_layers')
    names = [t[0] for t in hdr['tensors']]
    top = max((layer_of(x) for x in names if layer_of(x) is not None), default=-1)
    # llama.cpp counts the nextn (MTP) blocks inside block_count when the blocks stop below it (glm4moe, qwen35moe: GLM-5.3-Flash
    # 46 = 45 + 1, a qwen35moe file 49 = 48 + 1): the last nextn blocks are the MTP head. Files whose blocks run past
    # block_count keep the MTP blocks above it
    main = L - nextn if (L is not None and nextn and top < L) else L
    p = lambda k: per_layer(g(k))
    # a latent MoE (NemoChonk: moe_latent_size 768 in a 3072 model) routes the latent through its experts, as
    # from_mistral reads params.json expert_latent_dim; its experts are squared-ReLU pairs (up + down, no gate tensor)
    latent = p('moe_latent_size')
    mats = {m.group(1) for x in names for m in [re.search(r'\.ffn_(gate_up|gate|up|down)_exps\.', x)] if m}
    shape = {'gguf': True, 'name': kv.get('general.name'), 'arch': arch, 'block_count': main, 'E': p('expert_count'), 'k': p('expert_used_count'),
             'hidden': latent or p('embedding_length'), 'expert_ff': p('expert_feed_forward_length'), 'n_shared': p('expert_shared_count'),
             'mtp_layers': nextn, 'mtp_from': main if (main is not None and top >= main) else None,
             'files': [[f[0], f[1], f[2]] for f in hdr['files']]}
    if latent:
        shape['hidden_name'] = 'expert latent'
    if mats and not any('gate' in x for x in mats):
        shape['expert_mats'] = len(mats)
    if shape['n_shared'] is None and p('expert_shared_feed_forward_length'):
        shape['n_shared'] = 1  # GGUF stores one fused shared expert with its own width
    rows = [[t[0], t[1], gguf.type_name(t[2]), t[3]] for t in hdr['tensors']]
    # KV: attention layers = all, or every full_attention_interval-th one (hybrid linear-attention models)
    fai = g('full_attention_interval')
    n_attn = (main // fai) if (main and fai) else main
    mods = []
    cr = g('attention.compress_ratios')
    if isinstance(cr, list) and any(cr):
        mods.append('compress_ratios %s' % sorted(set(cr)))
    sw = g('attention.sliding_window')
    # which layers slide is in the header (sliding_window_pattern): each holds a window, not a cache that grows (Muse
    # Glimmer 1.5 Q4_K, 12-19: 39 of 52 layers windowed at 2048, read before as 52 growing layers, KV 4x too high). Not
    # with per-layer head counts or a hybrid interval, where the pattern's index is not the attention layer's
    slide = swa_layers(g('attention.sliding_window_pattern'), sw, n_attn) if (sw and not fai and not cr and not isinstance(g('attention.head_count_kv'), list)) else []
    if sw and not slide:
        mods.append('sliding window %s' % sw)
    if g('attention.indexer.head_count'):
        mods.append('sparse-attention indexer (top_k %s)' % g('attention.indexer.top_k'))
    kvl = g('attention.kv_lora_rank')
    if g('attention.sliding_window') and cr and not kvl:
        shape['kv'] = n(None, U, 'per-layer KV compression (%s) + sliding window %s: the cache size depends on the engine layout; not derived from the header' % (
            sorted(set(cr)), g('attention.sliding_window')))
    else:
        shape['kv'] = kv_estimate(n_attn or 0, g('attention.head_count_kv'), g('attention.key_length'), g('attention.value_length'), kvl,
                                  g('rope.dimension_count') if kvl else None, '; '.join(mods), src,
                                  sliding_layers=len(slide), sliding_window=sw if slide else None)
    return rows, shape


def from_hf(cfg, rows, src, nshards):
    tc = lambda *k, default=None: cfg_get(cfg, *k, default=default)
    L = tc('num_hidden_layers')
    lt = tc('layer_types') or []
    linear = [i for i, x in enumerate(lt) if 'linear' in str(x)]
    # nemotron_h: one character a layer, M a Mamba-2 mixer, * attention, E an MoE block, - a dense MLP
    pat = tc('hybrid_override_pattern') if not lt else None
    if pat:
        linear = [i for i, c in enumerate(pat) if c == 'M']
    shape = {'name': (cfg.get('architectures') or ['?'])[0], 'arch': tc('model_type'), 'block_count': L,
             'E': tc('n_routed_experts', 'num_experts', 'num_local_experts'), 'k': tc('num_experts_per_tok', 'moe_topk', 'top_k'),
             'hidden': tc('hidden_size'), 'expert_ff': tc('moe_intermediate_size'),
             'n_shared': tc('n_shared_experts', 'num_shared_experts', default=1 if tc('shared_expert_intermediate_size') else None),
             'mtp_layers': tc('num_nextn_predict_layers', 'mtp_num_hidden_layers'), 'linear_layers': linear, 'files': nshards,
             # DeepSeek / GLM safetensors put each next-token layer after the main stack (model.layers.{L}); GLM-5.1 12-20:
             # layer 78's 18 GiB of experts counted as a 77th MoE layer and the MTP read as absent
             'mtp_from': L if (L and tc('num_nextn_predict_layers')) else None}
    if tc('dspark_n_routed_experts'):
        shape['draft_note'] = 'DSpark draft config in config.json: %s routed experts, top-%s, block %s, target layers %s' % (
            tc('dspark_n_routed_experts'), tc('dspark_num_experts_per_tok'), tc('dspark_block_size'), tc('dspark_target_layer_ids'))
    full = [i for i, x in enumerate(lt) if 'full' in str(x) or 'sparse' in str(x)] if lt else list(range(L or 0))
    sliding = [i for i, x in enumerate(lt) if 'sliding' in str(x)]
    window = tc('sliding_window')
    gn = tc('global_attention_every_n_layers')   # Ergo: every 4th layer global, the rest a local window
    swp = tc('sliding_window_pattern')           # Gemma 3: every 6th layer global, the rest hold sliding_window (int in config.json)
    if pat:
        full, sliding = [i for i, c in enumerate(pat) if c == '*'], []
    elif gn and not lt and L:
        full = [i for i in range(L) if (i + 1) % gn == 0]
        sliding, window = [i for i in range(L) if (i + 1) % gn], tc('local_attention_window')
    elif type(swp) is int and swp > 0 and not lt and L and window:
        sliding = swa_layers(swp, window, L)
        full = [i for i in range(L) if i not in set(sliding)]
    if not window:
        sliding = []   # a sliding layer with no window in the config: count only the full layers, as before
    mods = []
    cr = tc('compress_ratios')
    if isinstance(cr, list) and any(cr):
        mods.append('compress_ratios %s' % sorted(set(cr)))
    if tc('indexer_compress_ratio'):
        mods.append('indexer compress ratio %s' % tc('indexer_compress_ratio'))
    if tc('sliding_window') and cr:
        shape['kv'] = n(None, U, 'per-layer KV compression (%s) + sliding window %s: the cache size depends on the engine layout; not derived from config.json' % (
            sorted(set(cr)), tc('sliding_window')))
    else:
        shape['kv'] = kv_estimate(len(full) + len(sliding), tc('num_key_value_heads'), tc('head_dim') or (tc('hidden_size') // tc('num_attention_heads') if tc('num_attention_heads') else None),
                                  tc('v_head_dim'), tc('kv_lora_rank'), tc('qk_rope_head_dim'), '; '.join(mods), src,
                                  sliding_layers=len(sliding), sliding_window=window if sliding else None)
    return rows, shape


def from_mistral(cfg, rows, src, nshards):
    """Mistral's consolidated format: params.json instead of config.json (NemoChonk Nano and Flash, 12-16). The layers
    are sublayers of hybrid_layer_pattern (M a GDP linear-attention mixer, * a sparse-attention mixer, E an expert
    sublayer, - a dense MLP), numbered as the tensors are; routed experts are squared-ReLU pairs w1 (up) / w2 (down) that
    read the expert latent (expert_latent_dim), not the model width."""
    moe, pat = cfg.get('moe') or {}, cfg.get('hybrid_layer_pattern') or ''
    sq = cfg.get('ffn_type') == 'squared_relu'
    latent = moe.get('expert_latent_dim')
    shape = {'name': 'mistral consolidated (params.json)', 'arch': 'mistral5' if pat else 'mistral',
             'block_count': len(pat) or cfg.get('n_layers'), 'E': moe.get('num_experts'), 'k': moe.get('num_experts_per_tok'),
             'hidden': latent or cfg.get('dim'), 'hidden_name': 'expert latent' if latent else 'hidden',
             'expert_ff': moe.get('expert_hidden_dim'), 'n_shared': moe.get('num_shared_experts'),
             'expert_mats': 2 if sq else 3, 'mtp_layers': (cfg.get('mtp') or {}).get('n_layers'),
             'linear_layers': [i for i, c in enumerate(pat) if c == 'M'], 'files': nshards}
    nattn = pat.count('*') if pat else cfg.get('n_layers')
    dsa = cfg.get('dsa') or {}
    mods = []
    if dsa:
        mods.append('sparse attention (DSA) top_k %s with an indexer key of %s a token a layer' % (dsa.get('topk'), dsa.get('head_dim')))
        if dsa.get('fp8_kv_cache'):
            mods.append('fp8 KV cache in params.json (half these bytes)')
    shape['kv'] = kv_estimate(nattn or 0, cfg.get('n_kv_heads'), cfg.get('head_dim'), None, None, None, '; '.join(mods), src)
    return rows, shape


# ---------------------------------------------------------------- diff against the hand table
def diff_model(hand, m):
    rows = []
    v = lambda x: x.get('v') if isinstance(x, dict) and 'tag' in x else x
    for k in ('L', 'E', 'k', 'P'):
        if k in hand and k in m and hand[k] != m[k]:
            rows.append((k, hand[k], m[k]))
    if hand.get('layer_ids') and m.get('layer_ids') and hand['layer_ids'] != m['layer_ids']:
        rows.append(('layer_ids', '%d..%d (%d)' % (hand['layer_ids'][0], hand['layer_ids'][-1], len(hand['layer_ids'])),
                     '%d..%d (%d)' % (m['layer_ids'][0], m['layer_ids'][-1], len(m['layer_ids']))))
    it = m['intake']
    for hk, ik in (('experts_gib', 'experts_gib'), ('dense_gib', 'dense_gib')):
        if hk in hand:
            rows.append((hk + ' (hand, at base type) vs this source', v(hand[hk]), it[ik]))
    hl = sum(v(x['gib']) or 0 for x in hand.get('lookups') or [])
    if hl or it['lookup_gib']:
        rows.append(('lookups gib (hand) vs this source', round(hl, 2), it['lookup_gib']))
    hd = hand.get('draft') or {}
    rows.append(('draft/MTP (hand label) vs this source', hd.get('label'), v(m['mtp'])))
    if 'kv_bytes_per_token' in m:
        rows.append(('kv_bytes_per_token (new)', None, '%s %s' % (v(m['kv_bytes_per_token']), m['kv_bytes_per_token']['tag'])))
    return rows


def src_path(p):
    """a GGUF path as a card's src names it: a home directory becomes ~/ (any account: the cards ship in the public copy)"""
    return re.sub(r'^/(?:home|Users)/[^/]+/', '~/', p or '')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('path', nargs='?', help='GGUF path (local, or on --ssh HOST)')
    ap.add_argument('--ssh')
    ap.add_argument('--hf', help='Hugging Face repo id')
    ap.add_argument('--hf-file', help='a GGUF file inside the --hf repo (first shard)')
    ap.add_argument('--rev', default='main')
    ap.add_argument('--name', help='model key in the planner (file name for --write)')
    ap.add_argument('--reference', action='store_true', help='this source is the model reference quant: emit experts_gib/dense_gib too')
    ap.add_argument('--write')
    ap.add_argument('--diff')
    ap.add_argument('--header-out', help='save the raw tensor table (for fixtures)')
    a = ap.parse_args(argv)
    if a.hf and not a.hf_file:
        files = hf_files(a.hf, a.rev)
        cname = 'config.json' if 'config.json' in files or 'params.json' not in files else 'params.json'
        cfg = json.loads(http(hf_url(a.hf, cname, a.rev)))
        rows, nsh = hf_safetensors(a.hf, files, a.rev)
        src = 'HF %s@%s %s + %d safetensors headers' % (a.hf, a.rev, cname, nsh)
        raw = {'config': cfg, 'rows': rows}
        rows, shape = (from_hf if cname == 'config.json' else from_mistral)(cfg, rows, src, nsh)
    else:
        if a.hf:
            hdr = hf_gguf(a.hf, a.hf_file, hf_files(a.hf, a.rev), a.rev)
            src = 'HF %s@%s %s (GGUF headers, range requests)' % (a.hf, a.rev, a.hf_file)
        elif a.ssh:
            hdr = gguf_ssh(a.ssh, a.path)
            src = 'GGUF headers %s:%s' % (a.ssh, src_path(a.path))
        elif a.path:
            hdr = gguf_local(a.path)
            src = 'GGUF headers ' + src_path(a.path)
        else:
            ap.error('give a GGUF path, --ssh HOST PATH, or --hf REPO')
        raw = hdr
        rows, shape = from_gguf(hdr, src)
    if a.header_out:
        json.dump(raw, open(a.header_out, 'w'))
    m = summarise(rows, shape, src)
    if a.reference:
        m['experts_gib'] = n(m['intake']['experts_gib'], R, src + ': routed expert tensors')
        m['dense_gib'] = n(m['intake']['dense_gib'], R, src + ': all tensors except routed experts, lookup tables, MTP and vision')
    js = json.dumps(m, indent=1)
    if a.write:
        os.makedirs(os.path.dirname(os.path.abspath(a.write)), exist_ok=True)
        open(a.write, 'w').write(js + '\n')
    if a.diff:
        key = a.name
        hand = json.loads(Path(a.diff).read_text())['models'].get(key) if key else None
        print('== %s <- %s' % (key, src))
        print('  shape: L %s E %s k %s P %s hidden %s expert_ff %s shared %s; layers %s' % (
            m.get('L'), m.get('E'), m.get('k'), m.get('P'), m['hidden']['v'], m['expert_ff']['v'], m['n_shared']['v'], json.dumps(m['layers']['v'])[:160]))
        print('  GiB by class: ' + ', '.join('%s %.2f' % kv for kv in m['intake']['gib_by_class'].items()))
        print('  expert types: ' + json.dumps(m['intake']['expert_types']) + ('  bpw %.3f' % m['intake']['expert_bpw'] if 'expert_bpw' in m['intake'] else ''))
        print('  kv/token: %s [%s] %s' % (m['kv_bytes_per_token']['v'], m['kv_bytes_per_token']['tag'], m['kv_bytes_per_token']['src'][:200]))
        print('  mtp: %s%s' % (json.dumps(m['mtp']['v']), ('; ' + m['draft_heads']['v']) if 'draft_heads' in m else ''))
        if m['intake']['unclassified']:
            print('  unclassified: %s' % m['intake']['unclassified'][:8])
        if hand:
            for f, x, y in diff_model(hand, m):
                print('  %-48s %s -> %s' % (f, json.dumps(x), json.dumps(y)))
    elif not a.write:
        print(js)
    return 0


if __name__ == '__main__':
    sys.exit(main())
