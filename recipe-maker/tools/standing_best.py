#!/usr/bin/env python3
"""The standing best per card and role, against what each card serves now: the red line when a card runs something else.

data/path-families.json "standing" names, per card and role, the recipe we would run there today by the metric that matters
for the role (pools: accepted work per card-hour; seats and the household assistant: tok/s plus the quality gates), its path node, its evidence
(run rows, lab-notes-13f0 forecast ids) and how to recognize its server among the box's processes and containers. This reads each box
ONCE (one ssh: ps + docker ps), then says per card:

  MATCH    the standing best's server is running (live.running matches a line)
  DIFFERS  red: another server holds the card (live.card matches, live.running does not), so the card runs something
           older or other than its standing best
  CHOSEN   the entry records a deliberate other choice (chosen) and its server runs: not red, and the line says why and what
           it gives up. A server with no such record, or with one short of a field, stays DIFFERS
  IDLE     nothing serves the card
  UNREAD   the box did not answer (red to --check too: an unread card is no healthy card)

Each row keeps running (the process line or probe error, local only) and serving (a catalog label). The page regenerates
that label from the public catalog and the reading's state, never from cache text.

  tools/standing_best.py                     the table (card | standing best | running now | match)
  tools/standing_best.py --check             exit 1 on a DIFFERS or UNREAD card or an entry that does not hold (unknown node or run)
  tools/standing_best.py --json [--cache F]  machine form; --cache also writes it to F for the path tree page
  tools/standing_best.py --no-live           the table without reading the boxes (running now: not read)

homelab-doctor section 19 runs --check every 15 minutes and posts a DIFFERS line once, when it appears (owner 12-12: "doubling
down on the best things to compose in and rely on ... using old stuff just because we got it reliable misses the point").
"""
import argparse, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import ledger as LEDGER  # noqa: E402

FAMILIES = os.path.join(ROOT, 'data', 'path-families.json')
LEDGERS = ('runs/runs.jsonl', 'runs/screen.jsonl', 'runs/agent-smoke.jsonl')
PREDICTIONS = 'data/predictions-ledger.jsonl'
PROBE = "ps -eo args= 2>/dev/null | cut -c1-600; docker ps --format 'docker {{.Names}} {{.Image}} {{.Command}}' 2>/dev/null; true"
STATES = ('MATCH', 'CHOSEN', 'DIFFERS', 'IDLE', 'UNREAD')
# a deliberate choice of another server than the standing best: what runs and how to recognize it, why, and what it gives up
CHOSEN = ('node', 'recipe', 'running', 'why', 'gives_up', 'date', 'evidence', 'src')


def load(path=FAMILIES):
    """-> (standing entries, {node id: (model id, node)})"""
    fam = json.load(open(path))
    nodes = {}
    for f in fam['families']:
        for m in f['models']:
            for x in m.get('extra', []):
                nodes[x['id']] = (m['id'], x)
            for k, x in (m.get('overlay') or {}).items():
                nodes[k] = (m['id'], x)
    return (fam.get('standing') or {}).get('cards', []), nodes


def problems(entries, nodes, run_ids=None, forecast_ids=None):
    """the ways an entry does not hold: a missing field, a node the path tracker lacks (or a node not live), a regex that does
    not compile, a cited run row or forecast that does not exist (run_ids / forecast_ids None: not checked)"""
    out = []

    def record(who, key, rec, fields, role):
        for k in fields:
            if not rec.get(k):
                out.append('%s: %s.%s missing' % (who, key, k))
        n = nodes.get(rec.get('node'))
        if rec.get('node') and not n:
            out.append('%s: %s.node %s is not a path tracker node' % (who, key, rec['node']))
        elif n and n[1].get('state') in ('dead', 'parked', 'blocked'):
            out.append('%s: %s.node %s is %s, not a %s' % (who, key, rec['node'], n[1]['state'], role))
        for ev in rec.get('evidence') or []:
            if ev.startswith('runs/') and run_ids is not None and ev.split('#', 1)[-1] not in run_ids:
                out.append('%s: evidence %s is not a ledger row' % (who, ev))
            if ev.startswith('lab-notes-13f0 ') and forecast_ids is not None:
                ref = ev.split()[-1]
                if ref not in forecast_ids and ref not in nodes:
                    out.append('%s: evidence %s names no forecast or path node' % (who, ev))

    def regex(who, key, value):
        try:
            re.compile(value)
        except re.error as x:
            out.append('%s: %s does not compile: %s' % (who, key, x))
    for e in entries:
        who = e.get('id', '?')
        for k in ('id', 'card', 'box', 'role', 'metric', 'best', 'live'):
            if not e.get(k):
                out.append('%s: no %s' % (who, k))
        lv = e.get('live') or {}
        record(who, 'best', e.get('best') or {}, ('node', 'recipe', 'value', 'date', 'evidence', 'src'), 'standing best')
        for k in ('host', 'running', 'card'):
            if not lv.get(k):
                out.append('%s: live.%s missing' % (who, k))
            elif k != 'host':
                regex(who, 'live.' + k, lv[k])
        if 'chosen' in e:
            c = e['chosen'] or {}
            record(who, 'chosen', c, CHOSEN, 'server to choose')
            regex(who, 'chosen.running', c.get('running') or '')
    return out


def ledger_ids():
    ids = set()
    for rel in LEDGERS:
        p = os.path.join(ROOT, rel)
        if LEDGER.exists(p):
            ids.update(r.get('id') for r in LEDGER.rows(p))
    return ids


def forecast_ids():
    p = os.path.join(ROOT, PREDICTIONS)
    ids = set()
    if LEDGER.exists(p):
        for ln in LEDGER.lines(p):
            try:
                ids.add(json.loads(ln).get('id'))
            except ValueError:
                pass
    return ids


def read_box(host, timeout=25):
    """-> (lines, error): one ssh to the box (BatchMode), its process args and containers"""
    try:
        p = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', host, PROBE], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as x:
        return None, str(x)[:120]
    if p.returncode != 0 and not p.stdout:
        return None, (p.stderr.strip() or 'rc %d' % p.returncode)[:120]
    return p.stdout.splitlines(), None


def serving_label(entry, state):
    """Use only the published catalog and the reading's state. Wrapper arguments are not engine names."""
    if state == 'MATCH':
        return (entry.get('best') or {}).get('model') or 'its standing best'
    if state == 'CHOSEN':
        return entry['chosen']['recipe']
    return {'DIFFERS': 'another server', 'IDLE': 'nothing'}.get(state, 'not read')


def judge(entry, lines, error=None):
    """-> {'state', 'running', 'serving'}: one card's reading (lines: the box's process and container lines; None = not read).
    running is the local evidence (a process line or the probe's error); serving is what a page may show"""
    lv = entry['live']

    def reading(state, running):
        return {'state': state, 'running': running, 'serving': serving_label(entry, state)}

    if lines is None:
        return reading('UNREAD', error or 'not read')
    hit = next((l for l in lines if re.search(lv['running'], l)), None)
    if hit:
        return reading('MATCH', hit.strip()[:200])
    other = next((l for l in lines if re.search(lv['card'], l)), None)
    if other:
        c = entry.get('chosen') or {}
        if all(c.get(k) for k in CHOSEN) and re.search(c['running'], other):
            return reading('CHOSEN', other.strip()[:200])
        return reading('DIFFERS', other.strip()[:200])
    return reading('IDLE', 'nothing serves the card')


def standing(entries, live=True, reader=None):
    """-> rows: each entry with its reading (reader(host) -> (lines, error), default read_box; one read per host)"""
    reader = reader or read_box
    seen = {}
    rows = []
    for e in entries:
        h = e['live']['host']
        if live and h not in seen:
            seen[h] = reader(h)
        got = judge(e, *seen[h]) if live else {'state': 'UNREAD', 'running': 'not read (--no-live)', 'serving': 'not read'}
        rows.append({'id': e['id'], 'card': e['card'], 'role': e['role'], 'metric': e['metric'], 'best': e['best'],
                     **({'chosen': e['chosen']} if got['state'] == 'CHOSEN' else {}), **got})
    return rows


def table(rows):
    out = ['card | standing best | running now | match']
    for r in rows:
        b = r['best']
        out.append('%s | %s (%s; %s, %s) | %s | %s' % (r['card'], b['recipe'], b['value'], b['node'], b['date'], r['running'], r['state']))
    red = [r for r in rows if r['state'] == 'DIFFERS']
    out.append('standing best: %d cards, %s' % (len(rows), ', '.join('%d %s' % (sum(r['state'] == s for r in rows), s) for s in STATES)))
    out += ['CHOSEN %s: %s, not standing best %s (%s): %s; gives up: %s' % (
        r['card'], r['chosen']['recipe'], r['best']['node'], r['chosen']['date'], r['chosen']['why'], r['chosen']['gives_up'])
        for r in rows if r['state'] == 'CHOSEN']
    return '\n'.join(out + ['RED %s: runs "%s", standing best %s (%s)' % (r['card'], r['running'][:120], r['best']['node'], r['best']['date']) for r in red]
                     + ['UNREAD %s: %s' % (r['card'], r['running'][:120]) for r in rows if r['state'] == 'UNREAD'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--families', default=FAMILIES)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--cache')
    ap.add_argument('--no-live', action='store_true')
    a = ap.parse_args(argv)
    entries, nodes = load(a.families)
    bad = problems(entries, nodes, ledger_ids(), forecast_ids())
    rows = standing(entries, live=not a.no_live)
    doc = {'read_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'rows': rows, 'problems': bad}
    if a.cache:
        os.makedirs(os.path.dirname(os.path.abspath(a.cache)), exist_ok=True)
        with open(a.cache + '.tmp', 'w') as f:
            json.dump(doc, f, indent=1)
        os.replace(a.cache + '.tmp', a.cache)
    print(json.dumps(doc, indent=1) if a.json else table(rows) + ''.join('\nPROBLEM ' + p for p in bad))
    return 1 if a.check and (bad or any(r['state'] in ('DIFFERS', 'UNREAD') for r in rows)) else 0


if __name__ == '__main__':
    sys.exit(main())
