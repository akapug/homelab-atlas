"""What got better, and where we changed it: the two axes of the lever ledger (runs/levers.json + data/behaviour-levers.json).

A lever row says where something was changed (kind, class). It never said what it was for, so nobody could see that speed had
hundreds of climbs and right answers a few dozen (the owner's question, 2026-12-23). GOAL is what gets better, MEANS where the
change was made. A means is the row's existing kind, one of them (main_means); four are added for work the kinds have no word for.

Every lever has one main goal. A row's own 'goal' (set by hand) wins; without one, goal_of reads it from the row's lever text and
the numbers in its note. When the text names two goals, or none and the note holds no speed, the rule does not guess: goal_of
returns None and tools/levers.py refuses the row until somebody writes 'goal'. 'also' lists the other goals whose numbers the
row's record reads: it says what was looked at, not that it rose.

A cell's best gain comes only from a row's 'gain' {"x": 1.22, "text": "612 to 745 tok/s"}, or {"gone": true, "text": ...} for a fault
that stopped: a kept row whose number a person read, on a whole reply, turn or load, never on one kernel alone.
"""
import re

GOALS = (('speed', 'Speed', 'more words, prompts or finished turns a second'),
         ('room', 'Room', 'more agents at once, or longer conversations, on the same card'),
         ('smarts', 'Smarts', 'more right answers'),
         ('reliability', 'Reliability', 'stays up, loses no request or call, does not loop, says done only when it is done'),
         ('reach', 'Reach', 'runs on more and older hardware, or fits a bigger model on it'),
         ('cost', 'Cost', 'less power, memory, wear or money for the same work'))
GOAL_IDS = tuple(g[0] for g in GOALS)

# the lever ledger's kinds (tools/lever_conditions.json) as a reader names them; the last four are new, 'other' is a row with no kind
MEANS = (('drafting', 'Drafting ahead'), ('kernel', 'Kernels on the card'), ('batching-width', 'Batching and scheduling'),
         ('prompt-read', 'Prompt reading'), ('prefix-reuse', 'Reusing read prompts'), ('kv-cache', 'Conversation memory (KV)'),
         ('expert-placement', 'Where experts live'), ('page-cache-disk', 'Disk and page cache'), ('quant', 'Number format (quant)'),
         ('layer-split', 'Several cards'), ('cpu-threads', 'Processor threads'), ('sampler-thinking', 'Sampling and thinking'),
         ('harness', 'Harness (agent software)'), ('prompt', 'Prompt wording'), ('tries', 'Several tries and a judge'),
         ('training', 'Training (LoRA)'), ('neuron', 'Neuron and routing edits'), ('other', 'Other model, engine or box'))
MEANS_IDS = tuple(m[0] for m in MEANS)
# kinds written by hand outside the vocabulary, and the behaviour levers' own kinds
ALIAS = {'ear': 'other', 'power': 'other', 'vram-floor': 'other', 'attention': 'kernel',
         'lora-edit': 'training', 'control-vector': 'neuron', 'neuron': 'neuron', 'prompt': 'prompt'}
ADDED = (('neuron', r'\bsteer|control vector|rank-?1 |abliterat|edit site|closed-form'),
         ('training', r'\blora\b|fine-?tun|\bdpo\b|\bsft\b|tail trainer|adapter\b(?! streams)|trained for|post-train|train only'),
         ('tries', r'tournament|careful reviewer|as the reviewer|best of n|several drafts of'),
         ('prompt', r'prompt phrasing|tool text in the prompt|on our qwen4 pi lanes: (one|ask)|one read or grep call|ask for several tool calls'))
CLASS_KINDS = {'memory-tier': ('kv-cache', 'expert-placement', 'quant', 'page-cache-disk'), 'prompt-read': ('prompt-read', 'prefix-reuse'),
               'scheduler-slot': ('batching-width', 'cpu-threads', 'layer-split'), 'config-sampler': ('sampler-thinking', 'quant'),
               'compute-slow-path': ('kernel', 'drafting', 'cpu-threads', 'layer-split'), 'harness': ('harness',)}

# what a lever's own words say it is for
NAMES = {
    'reach': r'cpu[- ]only|with no card|non-intel|first light|\bport(ed)?\b|carry a stage|can an rtx|training card|for nvidia stages|'
             r"nvidia (variants|kernel forms)|whole on (lassie|z840|droopy)|on (z840's|droopy's|the) (quadro )?(rtx 6000|gtx 1080 ti)\b|lassie's mi25",
    'smarts': r'\bkl[d]?\b|top-1|\bquality\b|livecodebench|\blcb\b|as a tournament judge|smart agent|sampler vs|card sampler|default sampler|'
              r'\bprun|\breap\b|loop passes|clean-code false alarm|false-defect|\bsteer|careful reviewer|first reader of|reasoning effort|finished agent work',
    'reliability': r'loop (guard|pairs)|\bloops\b|crash|killing|no longer fail|surviv|open-ended loop|repeated tool calls|lost for good|'
                   r'calls a tool where|timeouts|\bnan\b',
    'room': r'kv pool|context cap|longer context|past 64k|past 262|how many concurrent|slots at \d|slots x per-slot|64 slots|more agents|k/v in vram|kv in vram|'
            r'long context|width past|int4 kv\b|parked chats',
    'cost': r'power[- ]cap|\bwatts?\b|thermal|power governor|off ram at',
}
# units a record's numbers come in
READS = {
    'speed': r'tok/s|turns?[ /](an |a )?h|/h\b|ttft|first[- ]token|prefill|\d ?ms\b|\d ?s\b|\d(\.\d+)?x\b|\bc1 \d|\bn[04]b? \d',
    'room': r'\d+ (x|slots|agents|lanes|sessions|conversations)\b|preemption|kv (pool|\d)|gib free|mib free',
    'smarts': r'\bkld?\b|top-1|\blcb\b|\d+ of \d+ (right|solved|tasks|targets)|solved|agent tasks|\d+/\d+ (agent )?tasks|needle|accepted/h',
    'reliability': r'\b0 (fatal|errors?|lost|failed|restarts)|lost \d|failed|crash|oom\b|nan\b|\bloops?\b',
    'cost': r'\d ?w\b|tok/s per w|rss|host (pins|peak)|junction|completion tokens',
}
NAMES_RE = {k: re.compile(v, re.I) for k, v in NAMES.items()}
READS_RE = {k: re.compile(v, re.I) for k, v in READS.items()}
ADDED_RE = tuple((k, re.compile(v, re.I)) for k, v in ADDED)
KEPT = ('kept', 'cured', 'worked-around', 'positive')


def _words(row):
    return ' '.join(str(row[k]) for k in ('note', 'quote', 'effect', 'before', 'after') if isinstance(row.get(k), (str, int, float)))


def goal_of(row, cites_runs=False):
    """(main goal or None, [other goals its record reads], 'hand' | 'rule', why); cites_runs: the row names ledger runs, which hold speeds"""
    title, body = str(row.get('lever') or row.get('what') or ''), _words(row)
    reads = [g for g in GOAL_IDS if g in READS_RE and READS_RE[g].search(body)]
    if row.get('goal'):
        main, how, why = row['goal'], 'hand', 'set by hand'
    else:
        named = [(g, m.group(0)) for g in GOAL_IDS if g in NAMES_RE for m in [NAMES_RE[g].search(title)] if m]
        how = 'rule'
        if len(named) == 1:
            main, why = named[0][0], 'the lever names it: ' + named[0][1]
        elif named:
            main, why = None, 'the lever names %s' % ' and '.join(g for g, _ in named)
        elif cites_runs or 'speed' in reads:
            main, why = 'speed', 'its record reads a speed and the lever names no other goal'
        else:
            main, why = None, 'the lever names no goal and its record reads no speed'
    return main, [g for g in reads if g != main], how, why


def kinds(row, find):
    """a row's mechanism kinds: its own, else those its lever text names, else the first two its whole text names"""
    if row.get('kind'):
        return list(row['kind']) if isinstance(row['kind'], list) else [row['kind']]
    t = str(row.get('lever') or '')
    whole = ' '.join(str(row.get(k) or '') for k in ('lever', 'note', 'quote', 'effect'))
    return [k for k, rx in find.items() if re.search(rx, t, re.I)] or [k for k, rx in find.items() if re.search(rx, whole, re.I)][:2]


def main_means(row, ks, find):
    """one means for a row: its own 'means', by hand; else an added means its text names; else, of its kinds, those of its class first, and of these the one its
    lever text names first. ks: kinds(row, find); find: {kind: regex} (tools/lever_conditions.json kinds)"""
    if row.get('means'):
        return row['means']
    title = str(row.get('lever') or '')
    for k, rx in ADDED_RE:
        if rx.search(title):
            return k
    ks = list(dict.fromkeys(ALIAS.get(k, k) for k in ks))
    ks = [k for k in ks if k in MEANS_IDS]
    if not ks or row.get('class') == 'ops' and not set(ks) - {'other'}:
        return 'other'
    own = [k for k in ks if k in CLASS_KINDS.get(row.get('class'), ())] or ks

    def first(k):
        m = re.search(find[k], title, re.I) if k in find else None
        return (m.start() if m else len(title), ks.index(k))
    return min(own, key=first)


def gain_problems(row):
    g = row.get('gain')
    if g is None:
        return []
    if not isinstance(g, dict) or not str(g.get('text') or '').strip() or not (isinstance(g.get('x'), (int, float)) or g.get('gone') is True):
        return ['gain needs text (what went from what to what) and x (the ratio, 1.22), or gone: true for a fault that stopped']
    bad = []
    if row.get('verdict') not in KEPT:
        bad.append('gain on a row that was not kept (%s)' % row.get('verdict'))
    if not g.get('gone') and g['x'] <= 1:
        bad.append('gain x %s is no gain' % g['x'])
    return bad


def problems(row, cites_runs=False):
    """why the checker refuses a row"""
    if row.get('goal') and row['goal'] not in GOAL_IDS:
        return ['goal %r is not one of %s' % (row['goal'], ', '.join(GOAL_IDS))]
    if row.get('means') and row['means'] not in MEANS_IDS:
        return ['means %r is not one of %s' % (row['means'], ', '.join(MEANS_IDS))]
    main, _, _, why = goal_of(row, cites_runs)
    out = [] if main else ['no goal: %s; write "goal": one of %s (what gets better)' % (why, ', '.join(GOAL_IDS))]
    return out + gain_problems(row)


def size(g):
    return float('inf') if g.get('gone') else g['x']


def mark(row, find, cites_runs, day):
    """what the page needs of a row's place in the table; ValueError when the row has no goal"""
    bad = problems(row, cites_runs)
    if bad:
        raise ValueError('lever %s: %s' % (str(row.get('lever') or row.get('id'))[:80], '; '.join(bad)))
    main, also, how, why = goal_of(row, cites_runs)
    return {'goal': main, 'also': also, 'goal_how': how, 'goal_why': why, 'means': main_means(row, kinds(row, find), find), 'date': day,
            'gain': row.get('gain')}


def behaviour_rows(cat):
    """data/behaviour-levers.json's levers in the ledger's shape, so one table counts both"""
    out = []
    for b in (cat or {}).get('levers', []):
        if b.get('outcome') is None:
            raise ValueError('behaviour lever %s has no outcome (how it ended: the lever ledger\'s verdict words)' % b.get('id'))
        mu = b.get('measured_under') or {}
        r = {'lever': b['what'], 'goal': b.get('goal'), 'means': ALIAS.get(b.get('kind')), 'verdict': b['outcome']}
        out.append(dict(r, id=b['id'], model=(b.get('fit_model') or {}).get('name', ''), box=mu.get('box', ''), **mark(r, {}, False, str(mu.get('date') or '')[:10])))
    return out


def table(rows):
    """goal by means over marked rows (mark): every row in exactly one cell; open and best are indices into rows"""
    cells = {}
    for i, r in enumerate(rows):
        c = cells.setdefault(r['goal'] + '|' + r['means'], {'n': 0, 'kept': 0, 'open': [], 'last': '', 'best': None})
        c['n'] += 1
        c['kept'] += r['verdict'] in KEPT
        c['last'] = max(c['last'], r['date'] or '')
        if r['verdict'] == 'open':
            c['open'].append(i)
        if r['gain'] and (c['best'] is None or size(r['gain']) > size(rows[c['best']]['gain'])):
            c['best'] = i
    return {'goals': [{'id': a, 'label': b, 'what': c} for a, b, c in GOALS], 'means': [{'id': a, 'label': b} for a, b in MEANS],
            'cells': cells, 'total': len(rows), 'by_hand': sum(r['goal_how'] == 'hand' for r in rows)}
