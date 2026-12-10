"""Research plans: one catalog, explicit dependencies, no execution or scheduling.

A frontier read visits the catalog once, then its dependency edges; it does not
scan run logs, launch a process per item, or infer a result from a file's presence.

The results cross-check is a separate, opt-in read: one pass over a results root
reads each README's "Plan:" line (the form a results land gate requires:
"Plan: <plan-id>:<step-id>[, ...]" or "Plan: none: <why>") and compares the
citations with the catalog. It reports; it never changes a step's state.
"""
from datetime import date, datetime, timezone
import json
import os
import re

STEP_STATES = {'todo', 'running', 'passed', 'failed', 'dropped'}
# the catalog ships publicly (publish/manifest.json, tests/test_export.py PlanPublishing): a write that binds a plan to our
# private task / job ids, host paths or lab result paths is refused here, at check --quick, not first at the export
PRIVATE_SHAPES = ((r'\bjob_[0-9a-f]{8,}', 'a fab job id'), (r'\btask/\d', 'a private task id'),
                  (r'/home/|/mnt/|/scratch/|/work/', 'a host path: name the box and folder in words'),
                  (r'b70-rig/', "a lab result path: write 'lab notes <record dir>'"))
# an id or binding (a string with no space) that the export's rewrite rules would change breaks the public copy's links
# (PlanPublishing: prose may lose a private name, an identifier never changes), so a write that holds one is refused too
MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'publish', 'manifest.json')
LEAD_STATES = {'untested', 'reproduced', 'failed', 'adopted'}
READ_LEVELS = {'full', 'abstract', 'highlights', 'memory', 'not-read'}
BIND_KINDS = {'models', 'nodes', 'levers', 'null_searches'}


def load(path):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError('duplicate plan JSON key: ' + key)
            out[key] = value
        return out
    with open(path, encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique)


def utc_today():
    return datetime.now(timezone.utc).date()


def ref(plan_id, step_id):
    return step_id if ':' in step_id else plan_id + ':' + step_id


def rewritten_identifiers(doc, manifest=MANIFEST):
    """(identifier, rule) for each string with no space that a publish/manifest.json rewrite rule matches"""
    if not os.path.exists(manifest):
        return []
    with open(manifest, encoding='utf-8') as f:
        rules = [re.compile(p) for p, _r, _why in json.load(f).get('rewrite', [])]
    def leaves(x):
        if isinstance(x, dict):
            for k, v in x.items():
                yield k
                yield from leaves(v)
        elif isinstance(x, list):
            for v in x:
                yield from leaves(v)
        elif isinstance(x, str):
            yield x
    return [(s, rule.pattern) for s in leaves(doc) if isinstance(s, str) and ' ' not in s for rule in rules if rule.search(s)]


def validate(doc, catalog, today=None):
    """Structural errors only. Staleness is a separate, actionable frontier flag."""
    today = today or utc_today()
    errors, graph, states, seen = [], {}, {}, set()
    if not isinstance(doc, dict) or type(doc.get('schema_version')) is not int or doc['schema_version'] != 1:
        return ['plans: schema_version must be 1']
    days = doc.get('settings', {}).get('stale_after_days') if isinstance(doc.get('settings'), dict) else None
    if type(days) is not int or days < 0:
        errors.append('plans: settings.stale_after_days must be a nonnegative integer (0 disables)')
    if not isinstance(doc.get('plans'), list):
        return errors + ['plans: plans must be a list']
    raw = json.dumps(doc, ensure_ascii=False)
    for shape, what in PRIVATE_SHAPES:
        hit = re.search(shape, raw)
        if hit:
            errors.append('plans: %r is %s; the catalog ships publicly' % (raw[max(0, hit.start() - 30):hit.end() + 20], what))
    errors += ['plans: identifier %r would be rewritten by the export rule %r; name it without the private word' % (s, p)
               for s, p in rewritten_identifiers(doc)]
    for plan in doc['plans']:
        if not isinstance(plan, dict):
            errors.append('plan: expected an object')
            continue
        pid = plan.get('id')
        if not isinstance(pid, str) or not pid.strip() or ':' in pid or pid in seen:
            errors.append('plan: missing, duplicate or invalid id')
            continue
        seen.add(pid)
        def issue(text):
            errors.append(pid + ': ' + text)
        if not isinstance(plan.get('goal'), str) or not plan['goal'].strip():
            issue('goal is required')
        if plan.get('state') not in ('open', 'closed'):
            issue('state must be open or closed')
        closed = plan.get('closed')
        if plan.get('state') == 'closed' and (not isinstance(closed, dict) or
                                             any(not isinstance(closed.get(k), str) or not closed[k].strip() for k in ('when', 'why', 'reopen'))):
            issue('a closed plan says when, why and what reopens it: closed {when, why, reopen}')
        binds = plan.get('binds')
        if not isinstance(binds, dict) or set(binds) - BIND_KINDS:
            issue('binds must name only catalog models, nodes, levers or null_searches')
        else:
            for kind, ids in binds.items():
                if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
                    issue(kind + ' bindings must be a list of IDs')
                    continue
                for ident in ids:
                    if ident not in catalog.get(kind, set()):
                        issue('unknown ' + kind + ' binding ' + ident)
        leads = plan.get('leads')
        if not isinstance(leads, list):
            issue('leads must be a list')
            leads = []
        lead_ids = set()
        for lead in leads:
            if not isinstance(lead, dict):
                issue('lead must be an object')
                continue
            lid = lead.get('id')
            if not isinstance(lid, str) or not lid.strip() or lid in lead_ids:
                issue('missing or duplicate lead id')
                continue
            lead_ids.add(lid)
            for key in ('url', 'claim', 'cost', 'fit'):
                if not isinstance(lead.get(key), str) or not lead[key].strip():
                    issue(lid + ': ' + key + ' is required')
            if not str(lead.get('url', '')).startswith('https://'):
                issue(lid + ': source must be an https URL')
            if (not isinstance(lead.get('read_level'), str) or lead['read_level'] not in READ_LEVELS or
                    not isinstance(lead.get('status'), str) or lead['status'] not in LEAD_STATES):
                issue(lid + ': invalid read level or status')
            if lead.get('status') != 'untested' and not evidence(lead.get('evidence')):
                issue(lid + ': reproduced/failed/adopted lead needs evidence.src')
        steps = plan.get('steps')
        if not isinstance(steps, list) or not steps:
            issue('at least one step is required')
            continue
        cited = set()
        for step in steps:
            if not isinstance(step, dict):
                issue('step must be an object')
                continue
            sid = step.get('id')
            if not isinstance(sid, str) or not sid.strip() or ':' in sid:
                issue('step needs a plain id')
                continue
            key = ref(pid, sid)
            if key in graph:
                issue('duplicate step ' + sid)
                continue
            needs = step.get('needs')
            if not isinstance(needs, list) or any(not isinstance(n, str) or not n.strip() for n in needs):
                issue(sid + ': needs must be a list of step IDs')
                needs = []
            graph[key] = [ref(pid, n) for n in needs]
            states[key] = step.get('state')
            for field in ('do', 'gate', 'falsifier'):
                if not isinstance(step.get(field), str) or not step[field].strip():
                    issue(sid + ': ' + field + ' is required')
            if not isinstance(step.get('state'), str) or step['state'] not in STEP_STATES:
                issue(sid + ': invalid step state')
            if step.get('state') in ('passed', 'failed') and not evidence(step.get('evidence')):
                issue(sid + ': passed/failed step needs evidence.src')
            try:
                updated = date.fromisoformat(step.get('updated', ''))
                if updated > today:
                    issue(sid + ': updated is in the future')
            except (TypeError, ValueError):
                issue(sid + ': updated must be an ISO date')
            refs = step.get('leads')
            if not isinstance(refs, list) or any(not isinstance(x, str) for x in refs):
                issue(sid + ': leads must be a list of IDs')
            else:
                cited.update(refs)
                for lid in refs:
                    if lid not in lead_ids:
                        issue(sid + ': unknown lead ' + lid)
            if plan.get('state') == 'closed' and step.get('state') in ('todo', 'running'):
                issue(sid + ': closed plan still has active work')
        for lid in sorted(lead_ids - cited):
            issue('lead cited by no step: ' + lid)
    for key, deps in graph.items():
        for dep in deps:
            if dep not in graph:
                errors.append(key + ': unknown prerequisite ' + dep)
            elif states[key] in ('passed', 'running') and states[dep] != 'passed':
                errors.append(key + ': active/passed step has unmet prerequisite ' + dep)
    visiting, visited = set(), set()
    def visit(key):
        if key in visiting:
            errors.append('plans: dependency cycle at ' + key)
            return
        if key in visited:
            return
        visiting.add(key)
        for dep in graph.get(key, []):
            if dep in graph:
                visit(dep)
        visiting.remove(key)
        visited.add(key)
    for key in graph:
        visit(key)
    return errors


def evidence(value):
    return (isinstance(value, list) and bool(value) and
            all(isinstance(x, dict) and isinstance(x.get('src'), str) and bool(x['src'].strip()) for x in value))


def frontier(doc, catalog, today=None):
    """First running work, else first runnable TODO, in declared priority order.

    Failed and dropped prerequisites never count as passing a gate. Structural
    errors suppress actionable output. A stale plan still shows its owed act.
    """
    today = today or utc_today()
    errors = validate(doc, catalog, today)
    flags, rows = list(errors), []
    if errors:
        return {'as_of': today.isoformat(), 'plans': rows, 'flags': flags}
    states = {ref(p['id'], s['id']): s['state'] for p in doc['plans'] for s in p['steps']}
    for plan in doc['plans']:
        steps = plan['steps']
        age = (today - max(date.fromisoformat(s['updated']) for s in steps)).days
        stale = (plan['state'] == 'open' and doc['settings']['stale_after_days'] > 0 and
                 age >= doc['settings']['stale_after_days'])
        if stale:
            flags.append(plan['id'] + ': stale (' + str(age) + ' days since any step update)')
        running = [s for s in steps if s['state'] == 'running']
        ready, blocked = [], []
        for step in steps:
            if step['state'] != 'todo':
                continue
            unmet = [ref(plan['id'], n) for n in step['needs'] if states[ref(plan['id'], n)] != 'passed']
            if unmet:
                blocked.append({'step': step['id'], 'needs': unmet})
            else:
                ready.append(step)
        next_step = (running or ready or [None])[0] if plan['state'] == 'open' else None
        state = ('closed' if plan['state'] == 'closed' else 'running' if running else 'ready' if ready else
                 'complete' if all(s['state'] in ('passed', 'dropped') for s in steps) else 'blocked')
        rows.append(dict(plan, frontier={'state': state, 'next': next_step, 'blocked': blocked,
                                        'failed': [s['id'] for s in steps if s['state'] == 'failed'],
                                        'running': [s['id'] for s in running], 'age_days': age, 'stale': stale,
                                        'next_age_days': (today - date.fromisoformat(next_step['updated'])).days if next_step else None}))
    return {'as_of': today.isoformat(), 'plans': rows, 'flags': flags}


PLAN_LINE = re.compile(r'^\**Plan\**:\**[ \t]*(.*)$', re.M)
NODE_TOKEN = re.compile(r'[A-Za-z0-9_.:-]+')


def result_citations(root):
    """{results dir name: [cited plan:step refs]} in one pass over `root`; a 'none:' line or no line cites nothing."""
    out = {}
    with os.scandir(root) as entries:
        dirs = sorted((e for e in entries if e.is_dir() and not e.name.startswith('.')), key=lambda e: e.name)
    for entry in dirs:
        try:
            with open(os.path.join(entry.path, 'README.md'), encoding='utf-8', errors='replace') as stream:
                match = PLAN_LINE.search(stream.read())
        except OSError:
            continue
        value = match.group(1).strip() if match else ''
        if value and not value.startswith('none:'):
            out[entry.name] = [x.strip() for x in value.split(',') if x.strip()]
    return out


def crosscheck(doc, catalog, citations):
    """Results citations against the catalog: (a) unknown ids, (b) cited todo/running steps, (c) evidence naming no node."""
    steps = {}
    for plan in doc.get('plans', []) if isinstance(doc, dict) else []:
        if isinstance(plan, dict) and isinstance(plan.get('id'), str):
            for step in plan.get('steps') or []:
                if isinstance(step, dict) and isinstance(step.get('id'), str):
                    steps[ref(plan['id'], step['id'])] = step
    unknown, cited = [], {}
    for name, refs in citations.items():
        for key in refs:
            if key in steps:
                cited.setdefault(key, []).append(name)
            else:
                unknown.append({'dir': name, 'ref': key})
    to_flip = [{'ref': key, 'state': steps[key]['state'], 'dirs': dirs} for key, dirs in sorted(cited.items())
               if steps[key].get('state') in ('todo', 'running')]
    nodes = set(catalog.get('nodes', ()))
    nodes |= {n.split(':', 1)[1] for n in nodes if ':' in n}
    def names_node(src):
        for word in NODE_TOKEN.findall(src):
            word = word.strip('.:')
            if word in nodes or any(part in nodes for part in word.split(':')):
                return True
        return False
    unevidenced = [{'ref': key, 'state': step['state']} for key, step in steps.items()
                   if step.get('state') in ('passed', 'failed') and
                   not any(isinstance(e, dict) and isinstance(e.get('src'), str) and names_node(e['src'])
                           for e in step.get('evidence') or [])]
    return {'cited_dirs': len(citations), 'unknown': unknown, 'to_flip': to_flip, 'unevidenced': unevidenced}


def text(result):
    lines = []
    for plan in result['plans']:
        f = plan['frontier']
        step = f['next']
        lines.append(f"{plan['id']}: {f['state']} | plan age {f['age_days']}d" + (' | STALE' if f['stale'] else ''))
        if step:
            lines.extend(('  ' + step['id'] + f" | step age {f['next_age_days']}d: " + step['do'], '  gate: ' + step['gate'],
                          '  falsifier: ' + step['falsifier']))
        for blocked in f['blocked']:
            lines.append('  blocked ' + blocked['step'] + ': ' + ', '.join(blocked['needs']))
        if f['failed']:
            lines.append('  failed gates: ' + ', '.join(f['failed']))
    check = result.get('results')
    if check:
        lines.append(f"results cross-check: {check['cited_dirs']} results dirs cite plan steps")
        for row in check['to_flip']:
            lines.append(f"  flip? {row['ref']} is {row['state']}, cited by " + ', '.join(row['dirs']))
        for row in check['unevidenced']:
            lines.append(f"  {row['ref']} is {row['state']}; its evidence names no path node")
    lines.extend('FLAG: ' + f for f in result['flags'])
    return '\n'.join(lines)
