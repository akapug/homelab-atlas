#!/usr/bin/env python3
"""Path tracker: data/path-families.json + Recipe Maker's summit paths (data/paths/*.json, read live) -> one self-contained
path-tree.html, an interactive collapsible tree-table (family -> model -> recipe lineage). Every best number travels with
what binds it and its next test; a negative result without its evidence shows as blocked (levers left), not dead.
Every node that names a model carries a variant id from data/variants.json (the quant, prune, fine-tune or re-quant it ran on);
a node with no resolvable variant is flagged in the build output (out['flags'], printed as FLAG: lines, --strict fails), never
guessed. A config-suspect node (open: a named setting, template, engine or placement is not proven best) names its
suspect and the one control run that settles it, or it is flagged. Each model's page section holds its variant table, with Recipe Maker's PREDICTED speed per layout (node report.js
--variants) beside the measured best, and quality as measured or UNMEASURED.
Run from the repo: python3 tools/path_tree.py [--out path-tree.html] [--strict] [--no-predict]
Plan cross-check: python3 -I tools/path_tree.py --frontier --results-root <results dir> [--strict] reads each results
README's Plan: line once and lists cited ids that do not exist (a flag), cited steps still todo or running (candidates to
flip) and passed/failed steps whose evidence names no path node."""
import argparse, json, os, re, sys, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import goals as GOALS   # what a path is for: the lever ledger's six goals, one list for both
# the node states the page draws (src/path-tree.html STATES gives each its glyph; tests/test_path_tree.py holds the two equal):
# a state outside this set is a build flag, never a page that throws in render
STATES = ('live', 'open', 'caveat', 'config-suspect', 'kept', 'blocked', 'parked', 'planned', 'dead', 'untested')
# config-suspect: the result is not a dead end but a config not yet proven best (a named setting, template, engine or
# placement). The path stays open; the node names that suspect and the one control run that would settle it. tools/lineage.py
# holds its lineage nodes to the same two fields (lineage --check), so both trackers share this one rule.
CONFIG_SUSPECT_FIELDS = ('suspect', 'control')


def config_suspect_missing(n):
    """the fields a config-suspect node lacks (blank counts as missing); [] for any other state"""
    if n.get('state') != 'config-suspect':
        return []
    return [k for k in CONFIG_SUSPECT_FIELDS if not (isinstance(n.get(k), str) and n[k].strip())]
import standing_best as SB   # the standing best per card and role (data/path-families.json "standing")
import variants as V   # the variants registry (data/variants.json): every node names the copy of the model it ran
import plans as P     # one research plan catalog; a frontier read never runs a model


def fmt_v(v):
    if isinstance(v, list):
        return f'{v[0]:g}-{v[1]:g}'
    return f'{v:g}' if isinstance(v, (int, float)) else str(v)


def rm_best(n):
    pts = n.get('points') or []
    if not pts:
        return '', ''
    one = [p for p in pts if p['agents'] == 1]
    many = max(pts, key=lambda p: p['agents'])
    bits = []
    if one:
        bits.append(f"1 agent {fmt_v(one[0]['per_agent']['v'])}")
    if many['agents'] > 1:
        bits.append(f"{many['agents']} agents {fmt_v(many['per_agent']['v'])} each ({fmt_v(many['aggregate']['v'])} total)")
    tags = {p['per_agent']['tag'] for p in pts}
    tag = 'PREDICTED' if tags == {'PREDICTED'} else 'MIXED' if 'PREDICTED' in tags else 'MEASURED'
    return '; '.join(bits) + ' tok/s', tag


def rm_src(s):
    s = (s or '').strip()
    return 'homelab/' + s[len('homelab '):] if s.startswith('homelab ') else s


def model_nodes(model, rm_dir, flags=None):
    """the path nodes of one model: its Recipe Maker path's nodes with the curated overlay applied, then its extra and untested
    nodes. A record the page cannot draw as written is appended to flags (when given) by model/node id: a state with no glyph,
    an untried that is not a list, an overlay next on a node Recipe Maker calls blocked (its next is RM's untried list)."""
    flags = [] if flags is None else flags
    nodes = []
    if model.get('rm_path'):
        d = json.load(open(os.path.join(rm_dir, 'data', 'paths', model['rm_path'] + '.json')))
        ov = model.get('overlay', {})
        for n in d['nodes']:
            o = ov.get(n['id'], {})
            v = n['verdict']
            st = o.get('state') or {'kept': 'kept', 'dropped': 'dead', 'blocked': 'blocked', 'open': 'open', 'parked': 'parked'}.get(v['state'], 'kept')
            if v['state'] == 'blocked' and o.get('state') == 'dead':
                st = 'blocked'   # RM says levers are left: an overlay may not call it dead
            if v['state'] == 'parked':
                st = 'parked'    # an owner's park is a decision recorded in RM: no curated overlay state outranks it
            if v['state'] == 'blocked' and o.get('next'):
                flags.append(f"{model['id']}/{n['id']}: overlay next on a node Recipe Maker calls blocked; its next is RM's untried "
                             f"list (edit verdict.untried in data/paths/{model['rm_path']}.json, drop the overlay next)")
            best, tag = rm_best(n)
            nodes.append({'id': n['id'], 'parents': n.get('parents') or [], 'short': o.get('short') or n['label'][:60],
                          'best': best, 'tag': tag, 'state': st,
                          'limit': o.get('limit') or ((v.get('binding') or {}).get('what') or v['why'] if st in ('dead', 'blocked') else ''),
                          'next': o.get('next') or ('untried: ' + '; '.join(v.get('untried') or []) if v.get('untried') else ''),
                          'ruled_out': v.get('ruled_out') or [], 'superseded_by': v.get('superseded_by', ''),
                          'suspect': o.get('suspect', ''), 'control': o.get('control', ''),
                          'mechanism': v.get('mechanism') or o.get('mechanism') or '',
                          'untried': v.get('untried') or o.get('untried') or [],
                          'detail': n['label'], 'box': n.get('box', ''), 'verdict': n['verdict']['why'],
                          'levers': n.get('levers', []), 'recipe': n.get('recipe', ''), 'src': rm_src(n.get('results')),
                          'parked': v.get('parked') if v['state'] == 'parked' else None,
                          # an engine-only step (no quant lever) takes its variant from this model's overlay: one RM path can
                          # back several models (qfn and eqfnc share qfn-odie-agents), so the RM node itself names none
                          'variant': o.get('variant'),
                          # a Recipe Maker path ranks its nodes by tokens a second: speed, unless the overlay says otherwise
                          'goal': o.get('goal', 'speed'),
                          'from_rm': model['rm_path']})
    for e in model.get('extra', []):
        nodes.append(dict({'parents': [], 'best': '', 'limit': '', 'next': '', 'detail': '', 'src': ''}, **e))
    for n in nodes:   # the same park record src/paths.py asks of an RM node: who, when, where it was said, what resumes it
        if n.get('state') not in STATES:
            flags.append(f"{model['id']}/{n['id']}: state {n.get('state')!r} has no page glyph (one of {', '.join(STATES)})")
        miss = config_suspect_missing(n)
        if miss:
            flags.append(f"{model['id']}/{n['id']}: a config-suspect node names its suspect (the unproven setting or placement) "
                         f"and its control (the one run that settles it); missing: {', '.join(miss)}")
        if not isinstance(n.get('untried', []), list):
            flags.append(f"{model['id']}/{n['id']}: untried is a list of levers, not {type(n['untried']).__name__}")
        p = n.get('parked')
        if n.get('state') == 'parked' and (not isinstance(p, dict) or any(not p.get(k) for k in ('by', 'when', 'src', 'resume'))):
            raise ValueError('%s node %s: a parked node names who parked it, when, its source and what resumes it: parked {by, when, src, resume}' % (model['id'], n['id']))
    for i, u in enumerate(model.get('untested', [])):
        nodes.append({'id': f'{model["id"]}-u{i}', 'parents': [], 'short': u['short'], 'best': '', 'state': 'untested',
                      'limit': u.get('note', ''), 'next': '', 'detail': '', 'src': '', **{k: u[k] for k in ('variant', 'variant_open', 'goal') if u.get(k)}})
    for n in nodes:   # owner 2026-11-15: a negative is a lead until its confounders are ruled out
        # A PATH IS DROPPED ONLY WITH EVIDENCE. "dead" needs the named cause WITH ITS COUNTS (mechanism), a non-empty
        # ruled_out list, and NO untried lever left - or a superseded_by. Anything else is "blocked", because a negative
        # whose confounders were never ruled out is a lead, not a dead end. The earlier check asked only for ruled_out
        # OR superseded_by, so a node could be called dead with a mechanism nobody had measured and levers still open.
        if n.get('state') == 'dead':
            has_evidence = (n.get('mechanism') and n.get('ruled_out') and not n.get('untried'))
            if not (has_evidence or n.get('superseded_by')):
                n['state'] = 'blocked'
                n['next'] = n.get('next') or 'unproven negative: record the mechanism with its counts, what was ruled out, and the lever to try next'
    for n in nodes:
        if n.get('goal') not in GOALS.GOAL_IDS:
            flags.append(f"{model['id']}/{n['id']}: goal {n.get('goal')!r} is not one of {', '.join(GOALS.GOAL_IDS)} (what gets better)")
    ids = {n['id'] for n in nodes}
    for n in nodes:
        n['parents'] = [p for p in n['parents'] if p in ids]
        if n.get('src', '').startswith(('b70-rig/', 'docs/')):
            n['src'] = 'homelab/' + n['src']
    return nodes


def plan_catalog(fam_file, rm_dir, cooked=None):
    """Resolve catalog identities once; a page build reuses its already-read nodes."""
    families = P.load(fam_file)['families'] if cooked is None else cooked
    levers = P.load(os.path.join(rm_dir, 'data', 'behaviour-levers.json'))
    models = [m for f in families for m in f['models']]
    return {'models': {m['id'] for m in models},
            'nodes': {m['id'] + ':' + n['id'] for m in models
                      for n in (model_nodes(m, rm_dir) if cooked is None else m['nodes'])},
            'levers': {x['id'] for x in levers['levers']},
            'null_searches': {x['id'] for x in levers.get('null_searches', [])}}


def plan_frontier(fam_file, rm_dir, plans_file=None, today=None, results_root=None):
    """The owed steps; with results_root, also the results READMEs' Plan: citations checked against the catalog.
    A citation of a plan or step that does not exist is a flag (fails --strict); the rest is a report."""
    doc = P.load(plans_file or os.path.join(rm_dir, 'data', 'plans.json'))
    catalog = plan_catalog(fam_file, rm_dir)
    result = P.frontier(doc, catalog, today)
    if results_root:
        result['results'] = P.crosscheck(doc, catalog, P.result_citations(results_root))
        result['flags'].extend(f"results: {u['dir']} cites unknown plan step {u['ref']}"
                               for u in result['results']['unknown'])
    return result


def standing_table(fam_file, live_file=None):
    """Read only a known state and UTC timestamp from an explicit cache. Even a plausible old 'serving' label
    can contain a process argument. Derive page labels afresh from the published catalog."""
    entries, nodes = SB.load(fam_file)
    live, read_at = {}, None
    if live_file and os.path.exists(live_file):
        with open(live_file) as f:
            doc = json.load(f)
        stamp = doc.get('read_at')
        if isinstance(stamp, str) and re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z', stamp):
            read_at = stamp
        live = {r['id']: r.get('state') if r.get('state') in SB.STATES else 'UNREAD'
                for r in doc.get('rows', []) if r.get('id')}
    rows = []
    for e in entries:
        state = live.get(e['id'], 'UNREAD')
        if state == 'CHOSEN' and 'chosen' not in e:   # the cache is older than the record's removal
            state = 'UNREAD'
        rows.append({'id': e['id'], 'card': e['card'], 'role': e['role'], 'metric': e['metric'], 'best': e['best'],
                     **({'chosen': e['chosen']} if state == 'CHOSEN' else {}), 'state': state, 'serving': SB.serving_label(e, state), 'read_at': read_at if e['id'] in live else None})
    return rows, ['standing %s' % p for p in SB.problems(entries, nodes)]


def build(fam_file, rm_dir, variants_file=None, predict=True, plans_file=None, today=None, live_file=None):
    data = json.load(open(fam_file))
    reg = V.load(variants_file or os.path.join(rm_dir, 'data', 'variants.json'))
    idx, owners = V.index(reg), V.lever_owners(reg)
    pred = V.predictions(rm_dir) if predict else None
    out = {'about': data['about'], 'goals': [{'id': a, 'label': b, 'what': c} for a, b, c in GOALS.GOALS], 'families': [], 'flags': V.validate(reg)}
    out['standing'], sflags = standing_table(fam_file, live_file)
    out['flags'] += sflags
    used = {}
    by_id = {m['id']: m for f in data['families'] for m in f['models']}
    for f in data['families']:
        fam = {'id': f['id'], 'name': f['name'], 'models': []}
        for m in f['models']:
            nodes = model_nodes(m, rm_dir, out['flags'])
            if m.get('state') and m['state'] not in STATES:
                out['flags'].append(f"{m['id']}: model state {m['state']!r} has no page glyph (one of {', '.join(STATES)})")
            # variants_from: a model that runs another model's files (eqfnc is a post-train of the served QFN-Coder quants and
            # shares qfn's RM path) resolves every node as that model does: the RM node takes its variant from that model's
            # overlay when its own names none, and the variant must belong to that model's registry family
            vm = m.get('variants_from') or m['id']
            if vm != m['id']:
                src_ov = by_id[vm].get('overlay', {})
                for n in nodes:
                    if n.get('from_rm') and not n.get('variant'):
                        n['variant'] = (src_ov.get(n['id']) or {}).get('variant')
            for n in nodes:
                vid, flag = V.resolve_node(reg, m['id'], n, owners, vm)
                n['variant'] = vid
                n['variant_label'] = idx[vid][1]['label'] if vid else ''
                n['variant_open'] = n.get('variant_open', '')
                if flag:
                    n['variant_flag'] = flag
                    out['flags'].append(flag)
                if vid and n['id'] not in used.get(vid, []):
                    used.setdefault(vid, []).append(n['id'])
            fam['models'].append({k: m.get(k, '') for k in ('id', 'name', 'size', 'role', 'state', 'links', 'rm_path', 'variants_from')} | {'nodes': nodes})
        out['families'].append(fam)
    models = {m['id'] for f in out['families'] for m in f['models']}
    out['variant_tables'] = []
    for vf in reg['families']:
        if vf.get('path_model') and vf['path_model'] not in models:
            out['flags'].append(f'registry family {vf["id"]}: path model {vf["path_model"]!r} is not in the path families file')
        out['variant_tables'].append({'id': vf['id'], 'name': vf['name'], 'path_model': vf.get('path_model'), 'base': vf['base'],
                                      'rows': V.family_rows(reg, vf, used, pred)})
    out['variant_notes'] = {'quality_line': reg['settings']['quality_line'], 'engine_line': reg['settings'].get('engine_line'),
                            'predicted': 'computed by node report.js --variants' if pred else 'not computed (needs node and a built data.json: python3 build.py)',
                            'layouts': [l['label'] for l in reg['settings']['layouts']]}
    # The explicit plan catalog is the only source of authored step ordering.
    # Legacy next text is not silently erased or interpreted as execution authority.
    out['planning'] = P.frontier(P.load(plans_file or os.path.join(rm_dir, 'data', 'plans.json')),
                                 plan_catalog(fam_file, rm_dir, out['families']), today)
    out['flags'].extend(out['planning']['flags'])
    for f in out['families']:
        for m in f['models']:
            m['plans'] = [p['id'] for p in out['planning']['plans']
                          if m['id'] in p['binds'].get('models', []) or
                          any(n.startswith(m['id'] + ':') for n in p['binds'].get('nodes', []))]
            for n in m['nodes']:
                n['plans'] = [p['id'] for p in out['planning']['plans']
                              if m['id'] + ':' + n['id'] in p['binds'].get('nodes', [])]
    return out


if __name__ == '__main__':
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument('--rm', default=root, help='the Recipe Maker checkout whose data/paths are read')
    ap.add_argument('--families', default=os.path.join(root, 'data', 'path-families.json'))
    ap.add_argument('--template', default=os.path.join(root, 'src', 'path-tree.html'))
    ap.add_argument('--out', default=os.path.join(root, 'path-tree.html'))
    ap.add_argument('--strict', action='store_true', help='exit 1 on variant, plan integrity or plan staleness flags')
    ap.add_argument('--no-predict', action='store_true', help='skip the node call that prices variants')
    ap.add_argument('--plans', help='research plan catalog (default: data/plans.json in --rm)')
    ap.add_argument('--frontier', action='store_true', help='print owed research steps only; no page, predictions or execution')
    ap.add_argument('--json', action='store_true', help='machine-readable frontier')
    ap.add_argument('--results-root', help='with --frontier: results dirs whose README Plan: lines are checked against the plans')
    ap.add_argument('--standing-live', help='a tools/standing_best.py --cache file: the standing table shows its state and serving (never read unless named)')
    ap.add_argument('--as-of', type=P.date.fromisoformat, help='explicit UTC date for reproducible plan age checks')
    a = ap.parse_args()
    try:
        if a.frontier:
            result = plan_frontier(a.families, a.rm, a.plans, a.as_of, a.results_root)
            print(json.dumps(result, ensure_ascii=False) if a.json else P.text(result))
            sys.exit(1 if a.strict and result['flags'] else 0)
        if a.json or a.results_root:
            ap.error('--json and --results-root require --frontier')
        built = build(a.families, a.rm, predict=not a.no_predict, plans_file=a.plans, today=a.as_of, live_file=a.standing_live)
    except (OSError, ValueError, KeyError) as exc:   # name the key and where it was read: a bare 'verdict' hid a variants record for days
        at = traceback.extract_tb(exc.__traceback__)[-1]
        ap.exit(2, f'path_tree: {type(exc).__name__} {exc} at {os.path.relpath(at.filename, root)}:{at.lineno} in {at.name}\n')
    data = json.dumps(built, ensure_ascii=False).replace('</', '<\\/')
    open(a.out, 'w').write(open(a.template).read().replace('/*DATA*/null', data))
    for fl in built['flags']:
        print('FLAG:', fl, file=sys.stderr)
    print(a.out)
    sys.exit(1 if a.strict and built['flags'] else 0)
