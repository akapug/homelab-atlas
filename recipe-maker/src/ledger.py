"""The run ledger on disk: sealed segments plus one open file that runs are appended to.

A ledger named runs/runs.jsonl is read as runs/runs.0001.jsonl, runs/runs.0002.jsonl, ... (oldest first), then
runs/runs.jsonl. pack() seals plain-text segments, each at most MAX_OPEN_BYTES: no archive enters git (the never-track
guard refuses one), so the ledger stays diffable here and in a public copy. The gzip segments sealed before 2026-10-21
(runs.0001.jsonl.gz ... runs.0008.jsonl.gz) are still read in their place; history is never rewritten. Writers append to the open file only; after each append tools/record_run.py calls pack(), which seals
the rows older than KEEP_DAYS into the next segment once the open file passes MAX_OPEN_BYTES, so a checkout never
holds a ledger file over GIT_FILE_LIMIT. Sealed segments are never rewritten. src/ledger.js reads the same layout for
node. A writer passes track=True: inside a git work tree each new segment is marked intent-to-add, so it is never an
untracked file (git status lists it, git clean keeps it), and hint() names every file the write touched in one exact
git line; a commit of the open file alone would drop the rows the pack moved out of it.
  python3 src/ledger.py pack [LEDGER] [--max-bytes N] [--keep-days D] [--all]           seal rows (see pack())
  python3 src/ledger.py count [LEDGER]                                         rows per file
"""
import contextlib
import datetime
import fcntl
import glob
import gzip
import hashlib
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

GIT_FILE_LIMIT = 1 << 20          # no tracked file is larger than this (1 MiB)
MAX_OPEN_BYTES = 512 << 10        # pack seals rows once the open file passes this
KEEP_DAYS = 1                     # rows younger than this stay in the open file (they may still be corrected)
SEGMENT_DIGITS = 4
# A personal home path in a record: the shape tools/export_atlas.sh refuses and tools/curate.py writes as ~. The fab runner's
# service account (~/) names no person and stays. Writers store the ~ form; tools/check.py refuses any other (12-20:
# a hub home path sat in runs/bench.jsonl from 902b07cb32 on, and the never-track guard named it on every commit there).
HOME_PATH = re.compile(r'/(?:home|Users)/(?!fab/)[A-Za-z][A-Za-z0-9._-]*(?=/)')


def tilde(s):
    """s with each personal home path written as ~ (a non-string is returned as it is)"""
    return HOME_PATH.sub('~', s) if isinstance(s, str) else s


def base(path):
    return path[:-len('.jsonl')] if path.endswith('.jsonl') else path


def segments(path):
    rx = re.compile(re.escape(os.path.basename(base(path))) + r'\.\d{%d}\.jsonl(?:\.gz)?$' % SEGMENT_DIGITS)
    return sorted(p for p in glob.glob(glob.escape(base(path)) + '.*.jsonl*') if rx.match(os.path.basename(p)))


def files(path):
    """the ledger's files in read order: segments oldest first, then the open file when it exists"""
    return segments(path) + ([path] if os.path.exists(path) else [])


def exists(path):
    return bool(files(path))


def file_lines(f):
    """the non-blank lines of one ledger file (a .gz segment is read decompressed)"""
    with (gzip.open(f, 'rt', encoding='utf-8') if f.endswith('.gz') else open(f, encoding='utf-8')) as h:
        yield from (x for x in h if x.strip())


def lines(path):
    for f in files(path):
        yield from file_lines(f)


# the fields every run row carries, as (key, type): tools/record_run.validate checks them first, and src/runs_tables.load_runs
# refuses a ledger with a row short of one, naming the row (a hand-appended row without 'sources' once stopped build.py at a
# bare KeyError)
RUN_FIELDS = (('id', str), ('when', str), ('box', str), ('model', str), ('engine', str), ('recipe', dict), ('measured', dict),
              ('sources', list), ('tags', list))


def run_row_problems(row):
    """the RUN_FIELDS a run row lacks or holds with the wrong type, as text ([] when it has them all)"""
    return ['%s: missing or not %s' % (k, t.__name__) for k, t in RUN_FIELDS if not isinstance(row.get(k), t)]


CAVEATS = 'run_caveats.json'   # beside the ledger: dated caveats and corrections per run id (the rows stay as recorded)


def caveats(path):
    p = os.path.join(os.path.dirname(path), CAVEATS)
    if not os.path.exists(p):
        return {}
    with open(p, encoding='utf-8') as f:
        return {k: v for k, v in json.load(f).items() if k != '_doc'}


def overlay(row, cv):
    """the row as read: cv[id].correct sets measured fields (value + src) that the recorder got wrong; cv[id].recipe sets
    recipe fields by dotted path (value + src, the src under measured.src['recipe.<path>']); cv[id].kind adds
    measured.caveats [{kind, why, superseded_by}] (src in measured.src.caveats). A 'confounded' run is no clean measure of its
    recipe: no best-run pick, fit or speed score takes it; it stays in every run list with its caveat"""
    c = cv.get(row.get('id'))
    if not c:
        return row
    m = dict(row.get('measured') or {})
    src = dict(m.get('src') or {})
    for k, x in (c.get('correct') or {}).items():
        m[k], src[k] = x['v'], x['src']
    if c.get('kind'):
        m['caveats'] = list(m.get('caveats') or []) + [{k: c[k] for k in ('kind', 'why', 'superseded_by') if k in c}]
        src['caveats'] = c['src']
    recipe = json.loads(json.dumps(row.get('recipe') or {})) if c.get('recipe') else row.get('recipe')
    for k, x in (c.get('recipe') or {}).items():
        *up, last = k.split('.')
        node = recipe
        for p in up:
            node = node.setdefault(p, {})
        node[last], src['recipe.' + k] = x['v'], x['src']
    return dict(row, measured=dict(m, src=src), **({'recipe': recipe} if c.get('recipe') else {}))


def rows(path, raw=False):
    """the ledger's rows in order; unless raw, with the caveats file beside it applied (overlay)"""
    out = [json.loads(x) for x in lines(path)]
    cv = {} if raw else caveats(path)
    return [overlay(r, cv) for r in out] if cv else out


def caveated(row):
    """the caveat kinds that keep a run out of best-run picks, fits and speed scores"""
    return [c['kind'] for c in (row.get('measured') or {}).get('caveats') or [] if c.get('kind') == 'confounded']


def when(row):
    """the row's run time as an aware datetime, None when it has none"""
    s = str(row.get('when') or '')
    m = re.match(r'(\d{4}-\d\d-\d\d)(?:T(\d\d):(\d\d)(?::(\d\d))?)?', s)
    if not m:
        return None
    d = datetime.datetime.strptime(m.group(1), '%Y-%m-%d').replace(tzinfo=datetime.timezone.utc)
    return d + datetime.timedelta(hours=int(m.group(2) or 0), minutes=int(m.group(3) or 0), seconds=int(m.group(4) or 0))


# 12-10: two writers sealed the same segment number. In one checkout, two appends at once both read len(segments)+1; across
# lanes, every worktree off one master counted the same segments, so two lanes each sealed runs.0419.. with different rows
# and the second land conflicted (add/add). Now every pack runs under one lock in the repo's common git dir (shared by the
# main checkout and every lane worktree on this host), takes the next number above both the segments it can see and the
# highest number any worktree has sealed (a registry beside the lock), and never overwrites a segment file.
_LOCK_DEPTH = {}


def _common_dir(path):
    p = git(path, 'rev-parse', '--path-format=absolute', '--git-common-dir')
    return p.stdout.strip() if p is not None and not p.returncode and p.stdout.strip() else None


def _registry(path):
    """(registry file, this ledger's key) when path sits in a git work tree, else (None, None)"""
    common = _common_dir(path)
    top = git(path, 'rev-parse', '--show-toplevel')
    if not common or top is None or top.returncode:
        return None, None
    key = os.path.relpath(os.path.realpath(os.path.abspath(base(path))), os.path.realpath(top.stdout.strip()))
    return os.path.join(common, 'fitviz-ledger-shards.json'), key


@contextlib.contextmanager
def lock(path):
    """exclusive lock for every write to the ledger at path, shared by all worktrees of its repo; re-entrant in a process"""
    common = _common_dir(path)
    if common:
        lp = os.path.join(common, 'fitviz-ledger.lock')
    else:   # outside git: a lock beside no data file (the ledger's directory stays exactly the rows written)
        tag = hashlib.sha1(os.path.realpath(os.path.dirname(os.path.abspath(path))).encode()).hexdigest()[:16]
        lp = os.path.join(tempfile.gettempdir(), 'fitviz-ledger-%s.lock' % tag)
    if _LOCK_DEPTH.get(lp):
        _LOCK_DEPTH[lp] += 1
        try:
            yield
        finally:
            _LOCK_DEPTH[lp] -= 1
        return
    with open(lp, 'a') as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        _LOCK_DEPTH[lp] = 1
        try:
            yield
        finally:
            _LOCK_DEPTH[lp] = 0
            fcntl.flock(h, fcntl.LOCK_UN)


def _number(seg):
    m = re.search(r'\.(\d{%d})\.jsonl(?:\.gz)?$' % SEGMENT_DIGITS, seg)
    return int(m.group(1)) if m else 0


def next_number(path):
    """the next segment number: one above the highest seen here or sealed by any worktree of this repo (call under lock())"""
    n = max([_number(s) for s in segments(path)] or [0])
    reg, key = _registry(path)
    if reg and os.path.exists(reg):
        with open(reg, encoding='utf-8') as h:
            n = max(n, int((json.load(h) or {}).get(key, 0)))
    return n + 1


def _reserve(path, number):
    reg, key = _registry(path)
    if not reg:
        return
    data = {}
    if os.path.exists(reg):
        with open(reg, encoding='utf-8') as h:
            data = json.load(h) or {}
    data[key] = max(int(data.get(key, 0)), number)
    tmp = reg + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as h:
        json.dump(data, h, sort_keys=True)
    os.replace(tmp, reg)


def chunks(lines, cap):
    """consecutive groups of lines, each at most cap bytes (a single longer line is a group of its own)"""
    out, n = [[]], 0
    for x in lines:
        if out[-1] and n + len(x) > cap:
            out.append([])
            n = 0
        out[-1].append(x)
        n += len(x)
    return out


def git(path, *args):
    """git run in the directory of path; None when git is missing"""
    try:
        return subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(path)) or '.', *args], capture_output=True,
                              text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None


def track(segs):
    """mark new segments intent-to-add when they sit in a git work tree, so no sealed row lives only in an untracked
    file. An intent-to-add entry carries no content: a path-limited commit that names the segment commits it, a plain
    commit by another writer does not sweep it in. Outside git nothing happens; a failed add inside git raises."""
    for seg in segs:
        top = git(seg, 'rev-parse', '--show-toplevel')
        if top is None or top.returncode:
            continue
        p = git(seg, 'add', '--intent-to-add', '--', os.path.basename(seg))
        if p is None or p.returncode:
            raise SystemExit('ledger pack: %s is sealed but git add failed (%s): run git add -- %s before committing'
                             % (seg, (p.stderr if p else 'no git').strip(), seg))


def hint(path, before, mine=(), subject=None):
    """lines for a writer to print after an append to path: the exact git line that commits every ledger file the write
    touched (the open file and each segment sealed since before, the segment list read before the append), and the
    ids of uncommitted rows in those files that are not mine (they ride in that commit). [] outside git"""
    top = git(path, 'rev-parse', '--show-toplevel')
    if top is None or top.returncode:
        return []
    top = top.stdout.strip()
    touched = [path] + [s for s in segments(path) if s not in set(before)]
    rel = [os.path.relpath(os.path.realpath(f), os.path.realpath(top)) for f in touched]
    head = set()
    for r in rel:   # only the touched files ride in that commit; a row the pack moved was committed in HEAD's open file
        p = subprocess.run(['git', '-C', top, 'show', 'HEAD:' + r], capture_output=True, timeout=60)
        if not p.returncode:
            body = gzip.decompress(p.stdout) if r.endswith('.gz') else p.stdout   # the pre-10-21 segments are gzip
            head.update(x for x in body.decode('utf-8').splitlines() if x.strip())
    others = []
    for x in (x for f in touched for x in file_lines(f)):
        if x.rstrip('\n') not in head:
            rid = json.loads(x).get('id')
            if rid not in set(mine):
                others.append(str(rid))
    q = ' '.join(shlex.quote(r) for r in rel)
    out = ['ledger: commit every file this write touched: git -C %s add -- %s && git -C %s commit -m %s -- %s'
           % (shlex.quote(top), q, shlex.quote(top), shlex.quote(subject or 'ledger: ' + ', '.join(map(str, mine))), q)]
    if len(touched) > 1:
        out.append('ledger: the append sealed older rows into %s; a commit of %s alone would drop them from git'
                   % (', '.join(rel[1:]), rel[0]))
    if others:
        out.append('ledger: %d uncommitted row(s) of another writer ride in that commit: %s' % (len(others), ', '.join(others[:8]) + (' (+%d)' % (len(others) - 8) if len(others) > 8 else '')))
    return out


def pack(path, max_bytes=None, keep_days=None, everything=False, now=None, limit=None, track_git=False):
    """Seal the open file's oldest rows into the next segment. Without everything: when the open file is larger than
    max_bytes, seal only the leading rows older than keep_days (append order is kept, so packing stops at the first younger
    row). Independently, if the rows left would still pass limit (GIT_FILE_LIMIT), the fewest further leading rows are sealed,
    young ones too, so the open file always fits in git. Sealed rows go into plain-text segments of at most MAX_OPEN_BYTES each, as many as the rows need.
    With track_git, every new segment is marked tracked (track()) before the open file shrinks. Returns
    (rows sealed, the last segment written or None)."""
    with lock(path):
        return _pack(path, max_bytes, keep_days, everything, now, limit, track_git)


def _pack(path, max_bytes, keep_days, everything, now, limit, track_git):
    max_bytes = MAX_OPEN_BYTES if max_bytes is None else max_bytes
    keep_days = KEEP_DAYS if keep_days is None else keep_days
    limit = GIT_FILE_LIMIT if limit is None else limit
    if not os.path.exists(path) or (not everything and os.path.getsize(path) <= min(max_bytes, limit)):
        return 0, None
    with open(path, encoding='utf-8') as h:
        raw = [x for x in h if x.strip()]
    cut = (now or datetime.datetime.now(datetime.timezone.utc)) - datetime.timedelta(days=keep_days)
    old = lambda x: (when(json.loads(x)) or cut) < cut   # a row without a time stays open
    k = len(raw) if everything else next((i for i, x in enumerate(raw) if not old(x)), len(raw))
    left = list(itertools.accumulate((len(x.encode('utf-8')) for x in reversed(raw)), initial=0))[::-1]   # bytes from row i on
    k = max(k, next(i for i, n in enumerate(left) if n <= limit))
    if not k:
        return 0, None
    sealed = [(x if x.endswith('\n') else x + '\n').encode('utf-8') for x in raw[:k]]
    bodies = [b''.join(g) for g in chunks(sealed, MAX_OPEN_BYTES)]
    for body in bodies:
        if len(body) > GIT_FILE_LIMIT:
            raise SystemExit('ledger pack: a row of %d bytes is over %d' % (len(body), GIT_FILE_LIMIT))
    first = next_number(path)
    written = []
    for i, body in enumerate(bodies):
        seg = '%s.%0*d.jsonl' % (base(path), SEGMENT_DIGITS, first + i)
        with open(seg, 'xb') as h:   # a sealed segment is never overwritten
            h.write(body)
        written.append(seg)
        _reserve(path, first + i)
    if track_git:
        track(written)
    tmp = path + '.pack-tmp'
    with open(tmp, 'w', encoding='utf-8') as h:
        h.writelines(raw[k:])
    os.replace(tmp, path)
    return k, seg


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('pack', 'count'))
    ap.add_argument('ledger', nargs='?', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs', 'runs.jsonl'))
    ap.add_argument('--max-bytes', type=int, default=MAX_OPEN_BYTES)
    ap.add_argument('--keep-days', type=float, default=KEEP_DAYS)
    ap.add_argument('--all', action='store_true', help='seal every row now (a published snapshot)')
    a = ap.parse_args(argv)
    if a.cmd == 'pack':
        before = segments(a.ledger)
        k, seg = pack(a.ledger, a.max_bytes, a.keep_days, a.all, track_git=True)
        for x in hint(a.ledger, before, subject='ledger: pack %s' % os.path.basename(a.ledger)) if k else []:
            print(x)
        print('ledger pack: %s' % ('sealed %d rows into %s' % (k, seg) if k else 'nothing to seal'))
    for f in files(a.ledger):
        print('%s: %d bytes' % (f, os.path.getsize(f)))
    print('rows: %d' % len(rows(a.ledger)))


if __name__ == '__main__':
    main(sys.argv[1:])
