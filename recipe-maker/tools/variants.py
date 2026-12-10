#!/usr/bin/env python3
"""Variants registry reader (data/variants.json): every copy of a model we run, price or watch.

The path tracker (tools/path_tree.py) names a variant on every node through resolve_node; Recipe Maker prices a variant
with src/model.js variantReport (node report.js --variants). Nothing here guesses: a node that names no variant, or one the
registry does not hold, comes back with a flag, never a substitute; a reading a variant lacks is UNMEASURED, never borrowed
from another variant.

  python3 tools/variants.py --check     validate the registry and every path node; exit 1 on any problem
"""
import argparse, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNMEASURED = 'UNMEASURED'
PREFIXED = ('b70-rig/', 'docs/')   # lab-repo paths: shown with the homelab/ prefix, like the path nodes' sources
READING_ANCHORS = ('runs/runs.jsonl#', 'data/path-families.json#', 'README.md#')   # in-repo records: tests/test_variants.py resolves each
# the keys each measured reading must carry: the page renders them, and a reading missing one is a registry flag, never a crash
# an adapter edit's spec (data/variants.json edit): Recipe Maker plans the variant from it (base + edit), so each field is present
ADAPTER_EDITS = ('lora', 'steer')
ADAPTER_SPEC = ('adapter', 'rank', 'alpha', 'targets', 'layers', 'apply', 'quant')
READING_KEYS = {'fidelity': ('reference', 'path'), 'screen': ('verdict', 'path'), 'speed': ('tok_s', 'box', 'metric', 'path')}


def load(path=None):
    return json.load(open(path or os.path.join(ROOT, 'data', 'variants.json')))


def index(reg):
    """variant id -> (family, variant)"""
    return {v['id']: (f, v) for f in reg['families'] for v in f['variants']}


def validate(reg):
    """Structural problems of the registry itself, as a list of strings (empty = sound)."""
    bad, seen, kinds = [], set(), set(reg['settings']['kinds'])
    layouts = {l['id'] for l in reg['settings']['layouts']}
    if len(layouts) != len(reg['settings']['layouts']):
        bad.append('settings.layouts: a layout id repeats')
    for f in reg['families']:
        for v in f['variants']:
            i = v['id']
            if i in seen:
                bad.append(f'{i}: id repeats')
            seen.add(i)
            if v['kind'] not in kinds:
                bad.append(f'{i}: kind {v["kind"]!r} is not one of {sorted(kinds)}')
            if (v['kind'] == 'prune') != bool(v.get('prune')):
                bad.append(f'{i}: kind prune and the prune block must go together')
            p = v.get('prune')
            if p and not (0 < p['fraction'] < 1 and 0 < p['experts_kept'] < p['experts_total'] and p['method']):
                bad.append(f'{i}: prune needs a fraction in (0,1), experts_kept < experts_total and a method')
            if p and p['experts_total'] and abs((1 - p['experts_kept'] / p['experts_total']) - p['fraction']) > 0.005:
                bad.append(f'{i}: prune fraction {p["fraction"]} disagrees with {p["experts_kept"]} of {p["experts_total"]} experts kept')
            if not v.get('source') or v['source'].get('repo') is None:
                bad.append(f'{i}: no source repo')
            if v.get('total_bytes') is None and not v.get('bytes_src'):
                bad.append(f'{i}: no total_bytes and no note saying why')
            for k in READING_KEYS:
                rp = (v.get(k) or {}).get('path')
                if rp and not rp.startswith(PREFIXED + READING_ANCHORS):   # 12-06: two screens named a bare path-node id
                    bad.append(f'{i}: {k} path {rp!r} is not a lab file ({", ".join(PREFIXED)}) or an anchor ({", ".join(READING_ANCHORS)})')
                if missing_keys(v, k):
                    bad.append(f'{i}: {k} reading lacks {", ".join(missing_keys(v, k))} (a {k} reading carries {", ".join(READING_KEYS[k])})')
            if v.get('speed') and not isinstance(v['speed'].get('tok_s'), (int, float)):
                bad.append(f'{i}: speed without a number')
            if v.get('price_from') and v['price_from'] not in {x['id'] for ff in reg['families'] for x in ff['variants']}:
                bad.append(f'{i}: price_from {v["price_from"]} is not a variant')
            # a weight edit of a registry variant (a LoRA merge): edit_of names a variant of the same family, edit says what changed
            if bool(v.get('edit_of')) != bool(v.get('edit')):
                bad.append(f'{i}: edit_of and edit must go together')
            if v.get('edit_of') and v['edit_of'] not in {x['id'] for x in f['variants'] if x is not v}:
                bad.append(f'{i}: edit_of {v["edit_of"]} is not another variant of the family {f["id"]}')
            if v.get('edit') and (v['edit'].get('kind') not in set(reg['settings'].get('edit_kinds', [])) or not v['edit'].get('spec') or not v['edit'].get('path')):
                bad.append(f'{i}: edit needs a kind from settings.edit_kinds, a spec and the path of its record')
            # an adapter edit (a LoRA, a steer) is planned from its spec: the adapter, where it applies and how it is served; a
            # field may be null (UNKNOWN) but never absent, and it is merged into the weights or applied at runtime, nothing else
            ed = v.get('edit') or {}
            if ed.get('kind') in ADAPTER_EDITS:
                miss = [k for k in ADAPTER_SPEC if k not in ed]
                if miss or not ed.get('adapter') or ed.get('apply') not in ('merged', 'runtime'):
                    bad.append(f'{i}: a {ed["kind"]} edit names its adapter and apply (merged | runtime) and carries {", ".join(ADAPTER_SPEC)} (null = UNKNOWN)' + (f'; missing {", ".join(miss)}' if miss else ''))
    return bad


def lever_owners(reg):
    """(path model, lever) -> variant ids naming that lever; a lever owned twice cannot resolve a node."""
    own = {}
    for f in reg['families']:
        for v in f['variants']:
            for lv in v.get('levers', []):
                own.setdefault((f.get('path_model'), lv), []).append(v['id'])
    return own


def resolve_node(reg, model_id, node, owners=None, variants_from=None):
    """-> (variant id | None, flag | None). An explicit node['variant'] wins and must exist; else the node's Recipe Maker
    levers name one variant of its model; a node with no file yet (an untested idea, a planned or blocked lead) may say
    variant_open with its reason. Anything else is a flag.
    variants_from: the path model whose registry family the node's variants come from (a model that runs another model's
    files, path-families variants_from); model_id still names the node in a flag."""
    idx = index(reg)
    nid = f'{model_id}/{node.get("id", "?")}'
    model_id = variants_from or model_id
    if node.get('variant'):
        v = idx.get(node['variant'])
        if not v:
            return None, f'{nid}: variant {node["variant"]!r} is not in the registry'
        if v[0].get('path_model') != model_id:
            return None, f'{nid}: variant {node["variant"]!r} belongs to family {v[0]["id"]}, not model {model_id}'
        return node['variant'], None
    if node.get('variant_open'):
        return None, None   # a named reason: the node is an idea with no file yet
    owners = owners or lever_owners(reg)
    hits = sorted({o for lv in node.get('levers', []) for o in owners.get((model_id, lv), [])})
    if len(hits) == 1:
        return hits[0], None
    return None, f'{nid}: ' + ('levers name several variants ' + ', '.join(hits) if hits else 'no variant named (no variant field, no quant lever the registry knows)')


def src_url(s):
    return (s or {}).get('url')


def evidence(path):
    if not path:
        return ''
    return 'homelab/' + path if path.startswith(PREFIXED) else path


def missing_keys(v, k):
    """The keys READING_KEYS asks of reading k that variant v's reading lacks ([] when it has none or all of them)."""
    r = v.get(k)
    return [x for x in READING_KEYS[k] if r.get(x) in (None, '')] if r else []


def reading_text(v):
    """The three measured readings of one variant as page text; UNMEASURED when it has none. Never inherited. A reading that
    lacks a key READING_KEYS asks for reads INVALID (validate flags it), so one bad record cannot stop the page build."""
    fi, sc, sp = v.get('fidelity'), v.get('screen'), v.get('speed')
    bad = {k: 'INVALID: no ' + ', '.join(missing_keys(v, k)) for k in READING_KEYS if missing_keys(v, k)}
    if 'fidelity' in bad:
        fid = bad['fidelity']
    elif fi:
        bits = [f'KL {fi["kl_generated"]:g}'] if fi.get('kl_generated') is not None else []
        if fi.get('arg_values_earf') is not None:
            bits.append(f'tool-arg EARf {fi["arg_values_earf"]:g}')
        if fi.get('top1_generated') is not None:
            bits.append(f'top-1 {fi["top1_generated"]:g}')
        fid = ', '.join(bits) + f' vs {fi["reference"]}' if bits else UNMEASURED
    else:
        fid = UNMEASURED
    spd = bad.get('speed') or (f'{sp["tok_s"]:g} tok/s on {sp["box"]} ({sp["metric"]})' if sp else UNMEASURED)
    scr = bad.get('screen') or (sc['verdict'] if sc else UNMEASURED)
    return {'fidelity': fid, 'fidelity_path': evidence((fi or {}).get('path')), 'screen': scr,
            'screen_path': evidence((sc or {}).get('path')), 'speed': spd, 'speed_path': evidence((sp or {}).get('path'))}


def predictions(rm_dir):
    """node report.js --variants --json -> {variant id: [layout rows]}; None when node or data.json is missing (the page says so)."""
    try:
        r = subprocess.run(['node', os.path.join(rm_dir, 'report.js'), '--variants', '--json'], cwd=rm_dir, capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            return None
        rep = json.loads(r.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return {'rows': {x['id']: x for f in rep['families'] for x in f['rows']}, 'engine_line': rep.get('engine_line'), 'quality_line': rep.get('quality_line')}


def pred_cells(row):
    """PREDICTED speed per layout for one variant, as {label, text, fits}"""
    out = []
    for p in row['predicted']:
        if p['status'] == 'PREDICTED':
            out.append({'label': p['label'], 'text': f'PREDICTED {p["tok_s"]:.1f} tok/s', 'fits': True})
        elif p['status'] == 'DOES NOT FIT':
            out.append({'label': p['label'], 'text': 'does not fit', 'fits': False})
        else:
            return [{'label': 'all layouts', 'text': 'not priced: ' + p['why'], 'fits': False}]
    return out


def family_rows(reg, fam, nodes_by_variant, pred):
    rows = []
    for v in fam['variants']:
        r = {'id': v['id'], 'label': v['label'], 'kind': v['kind'], 'base': v.get('base') or fam['base']['name'],
             'source': v['source'].get('repo'), 'url': src_url(v['source']), 'quant': (v.get('quant') or {}).get('type'),
             'bpw': (v.get('quant') or {}).get('bpw'), 'bytes_gb': round(v['total_bytes'] / 1e9, 1) if v.get('total_bytes') else None,
             'bytes_note': v.get('bytes_src'), 'prune': v.get('prune'), 'note': v.get('note'), 'nodes': nodes_by_variant.get(v['id'], []),
             'foreign_base': bool(v.get('base'))}
        r.update(reading_text(v))
        r['predicted'] = pred_cells(pred['rows'][v['id']]) if pred and v['id'] in pred['rows'] else None
        rows.append(r)
    if pred:   # the what-if prunes of this family's bases, beside the registry rows
        for rid, row in pred['rows'].items():
            if row.get('whatif') and rid.split('@')[0] in {v['id'] for v in fam['variants']}:
                rows.append({'id': rid, 'label': row['label'], 'kind': 'prune', 'base': fam['base']['name'], 'source': 'what-if, not a file', 'url': None, 'quant': None, 'bpw': None,
                             'bytes_gb': round(row['total_bytes'] / 1e9, 1) if row.get('total_bytes') else None, 'bytes_note': 'derived from its base variant', 'prune': None, 'note': None,
                             'nodes': [], 'foreign_base': False, 'predicted': pred_cells(row), 'whatif': True, **reading_text({})})
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true')
    ap.parse_args()
    reg = load()
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import path_tree
    out = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT, predict=False)
    problems = out['flags']   # build's flags start with validate(reg)
    for p in problems:
        print('FLAG:', p)
    print(f'{sum(len(f["variants"]) for f in reg["families"])} variants, {len(problems)} problems')
    sys.exit(1 if problems else 0)
