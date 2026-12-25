"""What keeps the repo publishable: the run ledger in sealed gzip segments + an open file (src/ledger.py, src/ledger.js),
heat maps over 1 MiB written gzipped (tools/heatmap.py), no tracked file over 1 MiB, the page's data split out of index.html
(build.py page/*.js), the curated public copy (tools/curate.py by publish/manifest.json) and its scan (tools/export_atlas.sh)."""
import ast
import datetime
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import ledger as L  # noqa: E402
import heatmap as HM  # noqa: E402
# builddata lives beside this file. `python3 -m unittest tests.test_export` from the repo root puts the ROOT on the
# path, not tests/, so a bare `import builddata` fails there while `python3 tests/test_export.py` works. Put this file's
# own directory on the path first, so both invocations work.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import builddata  # noqa: E402  # noqa: E402

UTC = datetime.timezone.utc
DOC = 'docs' + '/'   # planted lab-note pointers are built at run time, so this file never matches the export scan
CURATE = os.path.join(ROOT, 'tools', 'curate.py')
EXPORT = os.path.join(ROOT, 'tools', 'export_atlas.sh')   # neither ships in the public copy: their tests skip there
NOW = datetime.datetime(2026, 10, 20, 12, 0, tzinfo=UTC)


class Caveats(unittest.TestCase):
    """runs/run_caveats.json beside the ledger: read by src/ledger.py and src/ledger.js alike; the rows on disk stay as recorded"""
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='caveats-')
        self.addCleanup(shutil.rmtree, self.d)
        self.p = os.path.join(self.d, 'runs.jsonl')
        rows = [{'id': 'a', 'when': '2026-10-21T23:34Z', 'measured': {'outcome': 'ok', 'wall_min': -1388.0, 'src': {'wall_min': 'kit'}}},
                {'id': 'b', 'when': '2026-10-22T01:27Z', 'measured': {'outcome': 'ok'}, 'recipe': {'conditions': {'ctx': 'unset', 'kv': 'f16'}}}]
        with open(self.p, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
        with open(os.path.join(self.d, L.CAVEATS), 'w') as f:
            json.dump({'_doc': 'x', 'a': {'kind': 'confounded', 'why': 'w', 'superseded_by': 'b', 'src': 's',
                                          'correct': {'wall_min': {'v': 52.0, 'src': 'stamps'}}},
                       'b': {'recipe': {'conditions.ctx': {'v': '4096', 'src': 'launcher'}}}}, f)

    def test_overlay_on_read_raw_on_request(self):
        a, b = L.rows(self.p)
        self.assertEqual(a['measured']['caveats'], [{'kind': 'confounded', 'why': 'w', 'superseded_by': 'b'}])
        self.assertEqual((a['measured']['wall_min'], a['measured']['src']), (52.0, {'wall_min': 'stamps', 'caveats': 's'}))
        self.assertEqual((L.caveated(a), L.caveated(b)), (['confounded'], []))
        self.assertEqual(L.rows(self.p, raw=True)[0]['measured']['wall_min'], -1388.0, 'the row on disk stays as recorded')
        self.assertEqual((b['recipe'], b['measured']['src']), ({'conditions': {'ctx': '4096', 'kv': 'f16'}}, {'recipe.conditions.ctx': 'launcher'}))
        self.assertEqual(L.rows(self.p, raw=True)[1]['recipe']['conditions']['ctx'], 'unset', 'a recipe correction leaves the row on disk alone')

    def test_node_reads_the_same_overlay(self):
        js = "const L = require(%s); const r = L.rows(%s); console.log(JSON.stringify([r[0].measured, L.caveated(r[0]), L.caveated(r[1]), r[1].recipe, r[1].measured]))" % (
            json.dumps(os.path.join(ROOT, 'src', 'ledger.js')), json.dumps(self.p))
        out = json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True, check=True).stdout)
        py = L.rows(self.p)
        self.assertEqual(out, [py[0]['measured'], ['confounded'], [], py[1]['recipe'], py[1]['measured']])

    def test_the_real_ledger_reads_ts1_confounded_with_its_wall(self):
        r = next(x for x in L.rows(os.path.join(ROOT, 'runs', 'runs.jsonl')) if x['id'] == 'droopy-v41-v41fs-ts1-0026')
        self.assertEqual(L.caveated(r), ['confounded'])
        self.assertEqual(r['measured']['wall_min'], 52.0)
        neg = [x['id'] for x in L.rows(os.path.join(ROOT, 'runs', 'runs.jsonl')) if ((x.get('measured') or {}).get('wall_min') or 0) < 0]
        self.assertEqual(neg, [], 'no negative wall time is read')


def row(i, day, model='m1'):
    return {'id': 'r%02d' % i, 'when': '2026-10-%02dT10:00Z' % day, 'model': model, 'pad': 'x' * 200}


def write_rows(path, rows):
    with open(path, 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)


def node_rows(path):
    js = "console.log(JSON.stringify(require(process.argv[1]).rows(process.argv[2]).map(r => r.id)))"
    p = subprocess.run(['node', '-e', js, os.path.join(ROOT, 'src', 'ledger.js'), path], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


class Ledger(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='ledger-')
        self.addCleanup(shutil.rmtree, self.d)
        self.p = os.path.join(self.d, 'runs.jsonl')
        self.rows = [row(i, d) for i, d in enumerate((14, 15, 16, 18, 19, 20, 20))]
        write_rows(self.p, self.rows)

    def ids(self):
        return [r['id'] for r in L.rows(self.p)]

    def test_small_open_file_is_left_alone(self):
        self.assertEqual(L.pack(self.p, max_bytes=1 << 20, keep_days=1, now=NOW), (0, None))
        self.assertEqual(L.segments(self.p), [])

    def test_pack_seals_the_older_leading_rows_and_keeps_order(self):
        k, seg = L.pack(self.p, max_bytes=100, keep_days=1, now=NOW)
        self.assertEqual((k, os.path.basename(seg)), (5, 'runs.0001.jsonl'))   # 14..19 at 10:00Z are older than 1 day
        self.assertEqual(self.ids(), [r['id'] for r in self.rows])
        with open(self.p) as f:
            self.assertEqual([json.loads(x)['id'] for x in f], ['r05', 'r06'])
        write_rows(self.p, self.rows[5:] + [row(7, 21)])   # a later append, then a second pack seals into segment 2
        k2, seg2 = L.pack(self.p, max_bytes=100, keep_days=0, now=datetime.datetime(2026, 10, 21, 12, 0, tzinfo=UTC))
        self.assertEqual((k2, os.path.basename(seg2)), (3, 'runs.0002.jsonl'))
        self.assertEqual(self.ids(), [r['id'] for r in self.rows] + ['r07'])
        self.assertEqual(node_rows(self.p), self.ids(), 'node reads the same rows in the same order')

    def test_two_lane_worktrees_never_seal_the_same_segment_number(self):
        # 12-10: two lanes off one master each sealed runs.0419.. with different rows; the second land conflicted.
        git = lambda *a: subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], check=True, capture_output=True)
        main = os.path.join(self.d, 'repo')
        os.makedirs(os.path.join(main, 'runs'))
        git('init', '-q', '-b', 'master', main)
        open(os.path.join(main, 'runs', 'runs.jsonl'), 'w').close()
        git('-C', main, 'add', '-A')
        git('-C', main, 'commit', '-qm', 'base')
        sealed = []
        for lane in ('a', 'b'):
            wt = os.path.join(self.d, 'wt-' + lane)
            git('-C', main, 'worktree', 'add', '-q', '-b', 'lane/' + lane, wt, 'master')
            p = os.path.join(wt, 'runs', 'runs.jsonl')
            write_rows(p, [row(0, 14), row(1, 15)])
            k, seg = L.pack(p, max_bytes=10, keep_days=1, now=NOW)
            self.assertEqual(k, 2)
            sealed.append(os.path.basename(seg))
        self.assertEqual(sealed, ['runs.0001.jsonl', 'runs.0002.jsonl'])

    def test_pack_takes_the_number_above_the_highest_and_never_overwrites(self):
        with open(os.path.join(self.d, 'runs.0003.jsonl'), 'w') as f:   # a gap: 0001 and 0002 are not here
            f.write(json.dumps(row(9, 1)) + '\n')
        k, seg = L.pack(self.p, max_bytes=100, keep_days=1, now=NOW)
        self.assertEqual((k, os.path.basename(seg)), (5, 'runs.0004.jsonl'))
        with open(os.path.join(self.d, 'runs.0003.jsonl')) as f:
            self.assertEqual([json.loads(x)['id'] for x in f], ['r09'])

    def test_pack_stops_at_the_first_young_or_undated_row(self):
        rows = [row(0, 14), {'id': 'nodate', 'model': 'm1'}, row(2, 14)]
        write_rows(self.p, rows)
        self.assertEqual(L.pack(self.p, max_bytes=10, keep_days=1, now=NOW)[0], 1)
        self.assertEqual([r['id'] for r in L.rows(self.p)], ['r00', 'nodate', 'r02'])

    def test_young_rows_still_fit_in_git(self):
        rows = [row(i, 20) for i in range(40)]   # all younger than keep_days, together over the limit
        write_rows(self.p, rows)
        size = os.path.getsize(self.p)
        limit = size // 3
        k, seg = L.pack(self.p, max_bytes=100, keep_days=1, now=NOW, limit=limit)
        self.assertLessEqual(os.path.getsize(self.p), limit)
        self.assertGreater(os.path.getsize(self.p) + len(json.dumps(rows[k - 1])) + 1, limit, 'only the fewest rows seal')
        self.assertEqual(self.ids(), [r['id'] for r in rows], 'contents and order kept')
        with open(seg) as f:
            self.assertEqual([json.loads(x) for x in f], rows[:k])
        write_rows(self.p, rows)
        for f in L.segments(self.p):
            os.remove(f)
        self.assertEqual(L.pack(self.p, max_bytes=100, keep_days=1, now=NOW, limit=size)[0], 0, 'under the limit young rows stay')

    def test_soft_pack_threshold_cannot_override_the_hard_limit(self):
        rows = [row(i, 20) for i in range(40)]
        write_rows(self.p, rows)
        size = os.path.getsize(self.p)
        limit = size // 3
        k, seg = L.pack(self.p, max_bytes=size + 1, keep_days=1, now=NOW, limit=limit)
        self.assertLessEqual(os.path.getsize(self.p), limit)
        self.assertGreater(k, 0)
        self.assertTrue(os.path.isfile(seg))
        self.assertEqual(self.ids(), [r['id'] for r in rows])

    def test_pack_all_and_a_ledger_of_segments_only(self):
        self.assertEqual(L.pack(self.p, everything=True)[0], len(self.rows))
        os.remove(self.p)
        self.assertTrue(L.exists(self.p))
        self.assertEqual(self.ids(), [r['id'] for r in self.rows])
        self.assertEqual(node_rows(self.p), self.ids())
        with open(L.segments(self.p)[0], 'rb') as f:
            self.assertEqual(len(f.read().splitlines()), len(self.rows))

    def test_older_gzip_segments_still_read_before_new_plain_ones(self):
        with gzip.open(os.path.join(self.d, 'runs.0001.jsonl.gz'), 'wt') as f:
            f.writelines(json.dumps(r) + '\n' for r in self.rows[:2])
        write_rows(self.p, self.rows[2:])
        k, seg = L.pack(self.p, max_bytes=100, keep_days=1, now=NOW)
        self.assertEqual((k, os.path.basename(seg)), (3, 'runs.0002.jsonl'))
        with open(seg, 'rb') as f:
            self.assertNotEqual(f.read(2), b'\x1f\x8b', 'new segments are plain text')
        self.assertEqual(self.ids(), [r['id'] for r in self.rows])
        self.assertEqual(node_rows(self.p), self.ids())

    def test_plain_pack_for_a_public_copy(self):
        k, seg = L.pack(self.p, everything=True)
        segs = L.segments(self.p)
        self.assertEqual(k, len(self.rows))
        self.assertEqual([os.path.basename(x) for x in segs], ['runs.0001.jsonl'])
        self.assertEqual(seg, segs[-1])
        with open(segs[0], 'rb') as f:
            self.assertEqual(f.read(2) != b'\x1f\x8b', True, 'plain text, not gzip')
        self.assertEqual(self.ids(), [r['id'] for r in self.rows])
        self.assertEqual(node_rows(self.p), self.ids())

    def test_plain_pack_splits_at_the_segment_cap(self):
        keep = L.MAX_OPEN_BYTES
        L.MAX_OPEN_BYTES = 600   # each row is about 260 bytes: two per segment
        self.addCleanup(setattr, L, 'MAX_OPEN_BYTES', keep)
        L.pack(self.p, everything=True)
        segs = L.segments(self.p)
        self.assertEqual([os.path.basename(x) for x in segs], ['runs.%04d.jsonl' % i for i in range(1, 5)])
        self.assertTrue(all(os.path.getsize(x) <= 600 for x in segs))
        self.assertEqual(self.ids(), [r['id'] for r in self.rows])
        self.assertEqual(node_rows(self.p), self.ids())
        self.assertEqual(L.chunks([b'x' * 700, b'y'], 600), [[b'x' * 700], [b'y']], 'a longer line is a group of its own')

    def test_oversized_later_row_refusal_leaves_the_ledger_unchanged(self):
        write_rows(os.path.join(self.d, 'runs.0001.jsonl'), [row(9, 14)])
        write_rows(self.p, [row(0, 14), dict(row(1, 14), pad='x' * L.GIT_FILE_LIMIT)])
        def snapshot():
            return {name: Path(self.d, name).read_bytes() for name in sorted(os.listdir(self.d))}
        before = snapshot()
        ids = self.ids()
        self.assertEqual(node_rows(self.p), ids)
        with self.assertRaisesRegex(SystemExit, r'ledger pack: a row of \d+ bytes is over \d+'):
            L.pack(self.p, everything=True)
        with self.subTest(conservation='inventory and exact bytes'):
            self.assertTrue(snapshot() == before, 'refused packing must not install any earlier chunk')
        with self.subTest(conservation='Python logical order'):
            self.assertEqual(self.ids(), ids)
        with self.subTest(conservation='Node logical order'):
            self.assertEqual(node_rows(self.p), ids)

    def test_record_run_append_packs_the_open_file(self):
        import record_run as RR
        real = json.loads(next(L.lines(os.path.join(ROOT, 'runs', 'runs.jsonl'))))
        write_rows(self.p, [dict(real, id='old-%d' % i, when='2026-10-01T00:00Z') for i in range(3)])
        keep = L.MAX_OPEN_BYTES
        L.MAX_OPEN_BYTES = 10
        self.addCleanup(setattr, L, 'MAX_OPEN_BYTES', keep)
        RR.append(dict(real, id='new', when=datetime.datetime.now(UTC).strftime('%Y-%m-%dT%H:%MZ')), self.p)
        self.assertEqual([os.path.basename(s) for s in L.segments(self.p)], ['runs.000%d.jsonl' % i for i in (1, 2, 3)], 'a 10-byte cap seals each row alone')
        self.assertEqual([r['id'] for r in L.rows(self.p)], ['old-0', 'old-1', 'old-2', 'new'])
        with open(self.p) as f:
            self.assertEqual([json.loads(x)['id'] for x in f], ['new'])
        with self.assertRaises(ValueError):   # a sealed id is still a duplicate
            RR.append(dict(real, id='old-1'), self.p)


class LedgerInGit(unittest.TestCase):
    """11-26: a freeze sealed 90 rows into an untracked data/predictions-ledger.0001.jsonl, and the documented commit of
    the open file alone would have dropped them from git. A writer's pack leaves no untracked ledger file, its hint names
    every file it touched, and the documented pathspec commit carries every row on disk."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='ledger-git-')
        self.addCleanup(shutil.rmtree, self.d)
        self.env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@t',
                        GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@t')
        os.makedirs(os.path.join(self.d, 'data'))
        self.p = os.path.join(self.d, 'data', 'predictions-ledger.jsonl')
        write_rows(self.p, [{'id': 'old-%d' % i, 'when': '2026-10-01T00:00Z'} for i in range(3)])
        with open(os.path.join(self.d, '.gitignore'), 'w') as f:
            f.write('/data/predictions-ledger.jsonl.lock\n')   # as the repo's own .gitignore
        self.git('init', '-q')
        self.git('add', '.gitignore', 'data/predictions-ledger.jsonl')
        self.git('commit', '-q', '-m', 'seed')
        keep = L.MAX_OPEN_BYTES
        L.MAX_OPEN_BYTES = 10   # every append seals the rows older than a day
        self.addCleanup(setattr, L, 'MAX_OPEN_BYTES', keep)

    def git(self, *args):
        p = subprocess.run(['git', '-C', self.d, *args], capture_output=True, text=True, env=self.env)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    def append(self, rid):
        import contextlib
        import io
        import batch_contract as B
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            B.append(self.p, {'id': rid, 'when': datetime.datetime.now(UTC).strftime('%Y-%m-%dT%H:%MZ')}, lambda old: True)
        return err.getvalue()

    def test_a_freeze_that_seals_a_segment_leaves_no_untracked_ledger_file(self):
        with open(self.p, 'a') as f:
            f.write(json.dumps({'id': 'sibling-row', 'when': '2026-10-01T00:00Z'}) + '\n')   # another seat, uncommitted
        err = self.append('mine')
        self.assertTrue(L.segments(self.p), 'the append sealed a segment')
        untracked = self.git('ls-files', '--others', '--exclude-standard', '--', 'data')
        self.assertEqual(untracked, '', 'a sealed segment is never an untracked file')
        self.assertIn('data/predictions-ledger.0001.jsonl', err, 'the hint names the segment')
        self.assertIn('git -C', err)
        self.assertIn('sibling-row', err, 'the hint names the other writer\'s uncommitted row')
        self.assertNotIn('old-0', err.split('ride in that commit:')[-1], 'committed rows are not foreign')
        line = next(x for x in err.splitlines() if 'commit every file' in x).split(': ', 2)[2]
        subprocess.run(line, shell=True, check=True, capture_output=True, env=self.env)
        self.assertEqual(self.git('status', '--porcelain', '--', 'data'), '', 'the printed line commits every touched file')
        self.assertEqual(self.committed_ids(), [r['id'] for r in L.rows(self.p)])

    def test_the_documented_pathspec_commit_carries_every_row(self):
        self.append('mine')
        self.git('commit', '-q', '-m', 'ledger: freeze mine', '--', 'data/predictions-ledger*.jsonl')
        self.assertEqual(self.committed_ids(), ['old-0', 'old-1', 'old-2', 'mine'])
        self.assertEqual(self.git('status', '--porcelain', '--', 'data'), '')

    def test_a_plain_commit_by_another_writer_does_not_sweep_the_segment(self):
        self.append('mine')
        self.git('commit', '-q', '--allow-empty', '-m', 'someone else')
        self.assertEqual(self.git('show', '--name-only', '--format=', 'HEAD'), '')

    def test_record_run_append_beside_a_gzip_segment(self):
        """11-26: hint() read every ledger file at HEAD as text, and the gzip segments sealed before 10-21
        (runs.0001.jsonl.gz ...) raised UnicodeDecodeError after record_run.append had written its row"""
        import contextlib
        import io
        import record_run as RR
        real = json.loads(next(L.lines(os.path.join(ROOT, 'runs', 'runs.jsonl'))))
        p = os.path.join(self.d, 'runs', 'runs.jsonl')
        os.makedirs(os.path.dirname(p))
        with gzip.open(os.path.join(self.d, 'runs', 'runs.0001.jsonl.gz'), 'wt', encoding='utf-8') as f:
            f.write(json.dumps(dict(real, id='gz-0', when='2026-10-01T00:00Z')) + '\n')
        write_rows(p, [dict(real, id='old-0', when='2026-10-01T00:00Z')])
        self.git('add', 'runs')
        self.git('commit', '-q', '-m', 'runs with a gzip segment')
        with open(p, 'a') as f:
            f.write(json.dumps(dict(real, id='sibling-run', when='2026-10-01T00:00Z')) + '\n')   # another seat, uncommitted
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            RR.append(dict(real, id='mine', when=datetime.datetime.now(UTC).strftime('%Y-%m-%dT%H:%MZ')), p)
        err = err.getvalue()
        self.assertEqual([os.path.basename(s) for s in L.segments(p)], ['runs.0001.jsonl.gz', 'runs.0002.jsonl', 'runs.0003.jsonl'],
                         'a 10-byte cap seals each older row alone')
        self.assertIn('runs/runs.jsonl runs/runs.0002.jsonl runs/runs.0003.jsonl', err, 'the hint names the open file and the new segments')
        self.assertNotIn('.gz', err, 'an untouched gzip segment is not in the commit line')
        foreign = err.split('ride in that commit:')[-1]
        self.assertIn('sibling-run', foreign)
        self.assertNotIn('old-0', foreign, 'a row the pack moved out of the committed open file is not foreign')
        self.assertNotIn('gz-0', foreign)
        self.assertEqual([r['id'] for r in L.rows(p)], ['gz-0', 'old-0', 'sibling-run', 'mine'])

    def committed_ids(self):
        out = []
        for name in sorted(self.git('ls-tree', '--name-only', 'HEAD', 'data/').split()):
            body = self.git('show', 'HEAD:' + name)
            out.append((name.count('.') == 1, [json.loads(x)['id'] for x in body.splitlines() if x.strip()]))
        return [i for _, ids in sorted(out) for i in ids]   # segments (more dots) first, then the open file


class FileSizes(unittest.TestCase):
    def test_no_tracked_file_over_the_limit(self):
        p = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, capture_output=True)
        if p.returncode:
            self.skipTest('not a git checkout')
        ledger = os.path.join('runs', 'runs.jsonl')
        big = [f for f in p.stdout.decode().split('\0') if f and f != ledger and os.path.exists(os.path.join(ROOT, f))
               and os.path.getsize(os.path.join(ROOT, f)) > L.GIT_FILE_LIMIT]
        self.assertEqual(big, [], 'over 1 MiB: build outputs are not tracked, big data ships gzipped')

    def test_the_open_ledger_fits_once_its_writer_packs(self):
        src = os.path.join(ROOT, 'runs', 'runs.jsonl')
        if not os.path.exists(src):
            self.skipTest('no open ledger')
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'runs.jsonl')
            shutil.copyfile(src, p)
            L.pack(p)
            self.assertLessEqual(os.path.getsize(p), L.GIT_FILE_LIMIT)


class HeatGzip(unittest.TestCase):
    def test_big_maps_are_written_gzipped_and_load(self):
        d = tempfile.mkdtemp(prefix='heat-')
        self.addCleanup(shutil.rmtree, d)
        src = sorted(f for f in os.listdir(os.path.join(ROOT, 'data', 'heat')) if f.endswith('.heatmap.json'))[0]
        m = HM.load(os.path.join(ROOT, 'data', 'heat', src))
        m.pop('_file', None)
        p = os.path.join(d, 'a.heatmap.json')
        self.assertEqual(HM.write(p, m), p)
        keep = HM.GZIP_OVER
        HM.GZIP_OVER = 100
        self.addCleanup(setattr, HM, 'GZIP_OVER', keep)
        self.assertEqual(HM.write(p, m), p + '.gz')
        self.assertFalse(os.path.exists(p), 'the stale plain copy is removed')
        got = HM.load_dir(d)
        self.assertEqual(list(got), [m['id']])
        self.assertEqual(got[m['id']]['digest'], m['digest'])
        with gzip.open(p + '.gz', 'rt') as f:
            self.assertEqual(f.read(), HM.dumps(m) + '\n')


@unittest.skipUnless(os.path.exists(CURATE), 'the publishing tool is not in this copy')
class IkBuildIds(unittest.TestCase):
    """ids of our engine builds in the copy: a rewritten commit becomes its sha on the public fork, a public commit stays,
    any other build of ours becomes the unpublished label, and ids of anything else (digests, other projects) stay"""
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='ikids-')
        self.addCleanup(shutil.rmtree, self.d)
        git = lambda repo, *a: subprocess.run(['git', '-C', repo, '-c', 'user.name=t', '-c', 'user.email=t' + '@' + 'example.org', *a],
                                              check=True, capture_output=True, text=True).stdout.strip()
        priv, fork = os.path.join(self.d, 'priv'), os.path.join(self.d, 'fork')
        sha = {}
        for repo in (priv, fork):
            os.makedirs(repo)
            git(repo, 'init', '-q')
        for name in ('up', 'mapped', 'gone', 'unshipped'):     # up: upstream; mapped: rewritten + on the fork; the rest never public
            git(priv, 'commit', '-q', '--allow-empty', '-m', name)
            sha[name] = git(priv, 'rev-parse', 'HEAD')
            if name == 'up':
                git(priv, 'update-ref', 'refs/remotes/upstream/main', sha['up'])
        git(fork, 'commit', '-q', '--allow-empty', '-m', 'rewritten')
        sha['new'] = git(fork, 'rev-parse', 'HEAD')
        git(fork, 'update-ref', 'refs/remotes/fork/main', sha['new'])
        self.cmap = os.path.join(self.d, 'commit-map')
        with open(self.cmap, 'w') as f:   # 'unshipped' was rewritten too, but its new sha is on no public ref
            f.write('old new\n%s %s\n%s %s\n' % (sha['mapped'], sha['new'], sha['unshipped'], 'e' * 40))
        self.sha = sha
        self.cfg = {'commit_map': self.cmap, 'private': [priv], 'public': {priv: ['refs/remotes/upstream'], fork: ['refs/remotes/fork']},
                    'unpublished': 'unpublished build', 'unpublished_tag': 'unpublished'}
        import curate
        self.C = curate

    def test_ids_map_stay_or_go(self):
        s = self.sha
        R = self.C.rules({'rewrite': [], 'ik_builds': self.cfg}, '')
        text = 'ik main %s; stack %s (dvocab-%s-nc); ik h2dstage-%s; rows-%s; build %s; digest sha256:%s; date 20261017' % (
            s['up'][:8], s['mapped'][:8], s['mapped'][:12], s['gone'][:8], s['unshipped'][:10], s['gone'][:9], 'ab12cd34ef56')
        self.assertEqual(self.C.rewrite(text, R),
                         'ik main %s; stack %s (dvocab-%s-nc); ik h2dstage-unpublished; rows-unpublished; build unpublished build; digest sha256:%s; date 20261017' % (
                             s['up'][:8], s['new'][:8], s['new'][:12], 'ab12cd34ef56'))
        row = self.C.rewrite_json({'id': 'r-' + s['gone'][:8], 'engine_build': 'h2dmain-' + s['mapped'][:8]}, R)
        self.assertEqual(row, {'id': 'r-' + s['gone'][:8], 'engine_build': 'h2dmain-' + s['new'][:8]}, 'ids are never rewritten')

    def test_uniform_character_build_ids_use_the_commit_map(self):
        with open(self.cmap, 'a') as f:
            for old in ('2' * 40, 'a' * 40):
                f.write('%s %s\n' % (old, self.sha['new']))
        R = self.C.rules({'rewrite': [], 'ik_builds': self.cfg}, '')
        for old in ('2' * 8, 'a' * 8):
            with self.subTest(old=old):
                self.assertEqual(self.C.rewrite('stack ' + old, R), 'stack ' + self.sha['new'][:8])
                self.assertEqual(self.C.rewrite('dvocab-' + old + '-nc', R), 'dvocab-' + self.sha['new'][:8] + '-nc')
        text = 'date 20261017; digest sha256:1234567890; digest sha256:abcdefabcdef'
        self.assertEqual(self.C.rewrite(text, R), text)

    def test_shipped_tests_get_the_same_build_names(self):
        man = {'rewrite': [['\\bdocs/\\d+', 'lab notes', 'a doc']], 'ik_builds': self.cfg}
        doc = 'docs/' + '42'   # split: the export scan reads this file
        line = "engine_build: 'h2dstage-%s' // %s" % (self.sha['gone'][:8], doc)
        self.assertEqual(self.C.rewrite(line, self.C.ik_rules(man)), "engine_build: 'h2dstage-unpublished' // " + doc)
        self.assertEqual(self.C.rewrite(line, self.C.rules(man, '')), "engine_build: 'h2dstage-unpublished' // lab notes")

    def test_export_refuses_without_the_commit_map(self):
        os.remove(self.cmap)
        with self.assertRaises(SystemExit):
            self.C.curate(os.path.join(self.d, 'out'), {'ik_builds': self.cfg, 'rewrite': []}, root=self.d)


@unittest.skipUnless(os.path.exists(CURATE), 'the publishing tool is not in this copy')
class Curate(unittest.TestCase):
    """tools/curate.py on a planted repo: the manifest decides what ships, the ledger is curated (skipped models out, fields
    dropped, degraded notes reduced to their class, sources replaced), pointers into lab notes are rewritten, ids are not"""
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='curate-')
        self.addCleanup(shutil.rmtree, self.d)
        src = self.src = os.path.join(self.d, 'repo')
        man = {'ship': ['README.md', 'build.py', 'runs/runs.jsonl', 'runs/labels.json', 'runs/levers.json', 'tests/*.js'],
               'never': {'runs/secret*': 'x'},
               'runs': {'skip_models': {'zz9': 'held back'}, 'drop': ['impression', 'measured.notes', 'recipe.src'],
                        'sources': 'lab notes', 'placeholder': ['measured.src'], 'labels_keep': ['class', 'phases', 'evidence'],
                        'labels_placeholder': ['evidence']},
               'rewrite': [['\\bdocs/\\d+', 'lab notes', 'a doc']], 'rewrite_skip': ['tests/*.js'],
               'results': 'results/RESULTS.md', 'recipes': {'keep': ['rk.json']}}
        def run(i, model, dec, deg=None, rid=None):
            m = {'outcome': 'ok', 'decode_tps': {'n4': dec, 'n0': dec / 2}, 'notes': 'see ' + DOC + '42', 'src': {'decode_tps': 'b1:~/runs/x.json'}}
            if deg:
                m['degraded'] = [deg]
            return {'id': rid or 'r%d' % i, 'when': '2026-10-%02dT10:00Z' % (10 + i), 'box': 'b1', 'model': model, 'engine': 'ik',
                    'recipe': {'id': rid or 'r%d' % i, 'label': 'per ' + DOC + '41', 'src': 'x'}, 'measured': m,
                    'sources': ['a long private run log path'], 'impression': 'felt fast'}
        rows = [run(0, 'ok1', 10.0), run(1, 'zz9', 99.0), run(2, 'ok1', 12.0, 'm0 prompt1 decoded 3.1 tok/s while ' + DOC + '42 ran', 'docs-42-run'),
                run(3, 'ok1', 11.0)]
        files = {
            'README.md': 'see ' + DOC + '45 for more\n',
            'build.py': "SRC = '" + DOC + "41 G6'\n",
            'runs/secret.txt': 'never\n',
            'tests/t.js': "recipe('r3.json'); // " + DOC + "9 stays in test code\n",
            'recipes/r3.json': json.dumps({'id': 'r3', 'note': DOC + '7'}),
            'recipes/r0.json': json.dumps({'id': 'r0'}),
            'recipes/rk.json': json.dumps({'id': 'rk'}),
            'runs/runs.jsonl': ''.join(json.dumps(r) + '\n' for r in rows),
            'runs/labels.json': json.dumps({'_doc': 'labels', 'docs-42-run': {'causes': [{'class': 'interference', 'phases': ['m0'], 'evidence': 'private'}]}}),
            'runs/levers.json': json.dumps({'levers': [{'lever': 'a', 'before': [{'run': 'r0'}], 'after': [{'run': 'r3'}]},
                                                      {'lever': 'b', 'before': [{'run': 'r1'}], 'after': [{'run': 'r3'}]}]}),
        }
        for rel, body in files.items():
            os.makedirs(os.path.dirname(os.path.join(src, rel)) or src, exist_ok=True)
            with open(os.path.join(src, rel), 'w') as f:
                f.write(body)
        for c in (['init', '-q'], ['add', '-A']):
            subprocess.run(['git', *c], cwd=src, check=True, capture_output=True)
        import curate
        self.C, self.man = curate, man
        self.out = os.path.join(self.d, 'out')
        self.rows, self.recipes, self.files = curate.curate(self.out, man, root=src, home='/home/' + 'someone')

    def test_what_ships(self):
        have = sorted(os.path.relpath(os.path.join(a, f), self.out) for a, _, fs in os.walk(self.out) for f in fs)
        # recipes: r3 is both the fastest clean run of (b1, ok1) and named by a test; rk is on the manifest's keep list;
        # r0 is none of these; secret.txt is 'never'
        self.assertEqual(have, ['README.md', 'build.py', 'recipes/r3.json', 'recipes/rk.json', 'runs/labels.json', 'runs/left_out.json', 'runs/levers.json',
                                'runs/runs.jsonl', 'tests/t.js'])

    def test_left_out_names_the_skipped_model_per_box(self):
        with open(os.path.join(self.out, 'runs', 'left_out.json')) as f:
            self.assertEqual(json.load(f), {'zz9': {'why': 'held back', 'runs': {'b1': 1}}})
        self.assertEqual(self.C.left_out([{'model': 'ok1', 'box': 'b1'}], {'skip_models': {'zz9': 'x'}}), {}, 'nothing skipped, no file')

    def test_a_kept_run_of_a_skipped_model_ships(self):
        # keep_runs names a run the public text already cites: it ships (as a measured marker), the model's other runs stay out
        cfg = dict(self.man['runs'], keep_runs={'cited': 'the README cites it'})
        rows = [{'id': 'cited', 'box': 'b1', 'model': 'zz9', 'measured': {}}, {'id': 'other', 'box': 'b1', 'model': 'zz9', 'measured': {}},
                {'id': 'plain', 'box': 'b1', 'model': 'ok1', 'measured': {}}]
        self.assertEqual([r['id'] for r in self.C.curate_rows(rows, dict(self.man, runs=cfg), {}, [])], ['cited', 'plain'])
        self.assertEqual(self.C.left_out(rows, cfg), {'zz9': {'why': 'held back', 'runs': {'b1': 1}}}, 'the kept run is not counted as left out')

    def test_private_network_receipts_cannot_escape_through_the_ledger(self):
        row = {'id': 'network-fixture', 'box': 'b1', 'model': 'ok1',
               'recipe': {'kind': 'network', 'network_prediction_identity': {'src': 'private fixture capture'}},
               'prediction': {'network': {'prediction_identity': {'src': 'private fixture capture'}}},
               'measured': {'outcome': 'ok', 'network_identity': {'src': 'private fixture capture'}}}
        with open(os.path.join(ROOT, 'publish', 'manifest.json')) as f:
            man = json.load(f)
        with self.assertRaisesRegex(ValueError, 'network.*catalog'):
            self.C.curate_rows([row], man, {}, [])
        public = dict(man, never={k: v for k, v in man['never'].items() if k != 'data/interconnects.json'})
        self.assertEqual(self.C.curate_rows([row], public, {}, [])[0]['id'], row['id'])
        held = dict(row, model=next(iter(man['runs']['skip_models'])))
        self.assertEqual(self.C.curate_rows([held], man, {}, []), [])

    def test_ledger_is_curated(self):
        rows = L.rows(os.path.join(self.out, 'runs', 'runs.jsonl'))
        self.assertEqual([r['id'] for r in rows], ['r0', 'docs-42-run', 'r3'], 'the skipped model is out; ids are never rewritten')
        for r in rows:
            self.assertNotIn('impression', r)
            self.assertNotIn('notes', r['measured'])
            self.assertNotIn('src', r['recipe'])
            self.assertEqual(r['sources'], ['lab notes'])
            self.assertEqual(r['measured']['src'], {'decode_tps': 'lab notes'}, 'each number keeps a source key')
            self.assertEqual(r['recipe']['label'], 'per lab notes')
        bad = rows[1]['measured']['degraded']
        self.assertEqual(bad, ['interference (m0 prompt)'], 'the label class plus the phase the note names, never the note')
        with open(os.path.join(self.out, 'runs', 'labels.json')) as f:
            self.assertEqual(json.load(f)['docs-42-run'], {'causes': [{'class': 'interference', 'phases': ['m0'], 'evidence': 'lab notes'}]})
        with open(os.path.join(self.out, 'runs', 'levers.json')) as f:
            self.assertEqual([lv['lever'] for lv in json.load(f)['levers']], ['a'], 'a lever on a left-out run goes')

    def test_rewrite_and_its_skip_list(self):
        with open(os.path.join(self.out, 'README.md')) as f:
            self.assertEqual(f.read(), 'see lab notes for more\n')
        with open(os.path.join(self.out, 'build.py')) as f:
            self.assertEqual(f.read(), "SRC = 'lab notes G6'\n")
        with open(os.path.join(self.out, 'tests', 't.js')) as f:
            self.assertIn(DOC + '9', f.read(), 'test code ships as written')
        with open(os.path.join(self.out, 'recipes', 'r3.json')) as f:
            self.assertEqual(json.load(f), {'id': 'r3', 'note': 'lab notes'})

    def test_rename_reaches_ids_keys_and_test_code(self):
        name = 'Pri' + 'vy'   # a private name the scan would refuse; built so this file does not carry it
        d = os.path.join(self.d, 'renamed')
        os.makedirs(os.path.join(d, 'tests'))
        files = {'runs.jsonl': json.dumps({'id': 'b1-' + name.lower() + '-a0', 'measured': {name.lower() + '_ms': 1}}) + '\n',
                 'levers.json': json.dumps({'levers': [{'after': [{'run': 'b1-' + name.lower() + '-a0'}]}]}),
                 'tests/t.js': "row('b1-" + name.lower() + "-a0')\n", 'keep.md': 'nothing to rename\n'}
        for rel, body in files.items():
            with open(os.path.join(d, rel), 'w') as f:
                f.write(body)
        man = {'rename': [['(?i)(?<![A-Za-z0-9])' + name.lower() + '(?![A-Za-z0-9])', 'pub', 'test']]}
        self.C.rename_copy(d, man)
        with open(os.path.join(d, 'runs.jsonl')) as f:
            self.assertEqual(json.loads(f.read()), {'id': 'b1-pub-a0', 'measured': {'pub_ms': 1}}, 'ids and keys are renamed too')
        with open(os.path.join(d, 'levers.json')) as f:
            self.assertEqual(json.load(f)['levers'][0]['after'][0]['run'], 'b1-pub-a0', 'the link to the row holds')
        with open(os.path.join(d, 'tests', 't.js')) as f:
            self.assertEqual(f.read(), "row('b1-pub-a0')\n", 'test code gets the same renaming')
        with open(os.path.join(d, 'bad.json'), 'w') as f:
            f.write('{"a": "' + name + '"}')
        with self.assertRaises(SystemExit):
            self.C.rename_copy(d, {'rename': [[name, '"', 'breaks the JSON']]})

    def test_manifest_strips_agent_names_and_ledger_prefixes(self):
        with open(os.path.join(ROOT, 'publish', 'manifest.json')) as f:
            R = self.C.rules(json.load(f), '')
        agent = 'lab-' + 'cla' + 'ude'
        self.assertEqual(self.C.rewrite('package (ik ' + 'hl' + '332-stack 0123abcd)', R), 'package (ik stack 0123abcd)')
        self.assertEqual(self.C.rewrite('stopped (' + agent + ' GO 10-20 23:12Z); x', R), 'stopped (approved); x')
        self.assertEqual(self.C.rewrite('asked by gpu-box-' + 'cla' + 'ude', R), 'asked by an agent')
        fam = 'co' + 'dex'   # an agent family named as the reviewer behind a prediction note (835d051, 10-28)
        for raw, want in (('NOTE (' + fam + '): k is a ratio', 'NOTE (review): k is a ratio'),
                          ('B stays PARKED (' + fam + '). Tool caveat', 'B stays PARKED (review). Tool caveat'),
                          ('CONDITIONAL (' + fam + ': k reduces)', 'CONDITIONAL (review: k reduces)'),
                          (fam + "'s selection rule applied", "the reviewer's selection rule applied"),
                          ('the ' + fam + ' three-way split', "the reviewer's three-way split"),
                          ('until ' + fam + ' confirms the path', 'until a reviewer confirms the path')):
            self.assertEqual(self.C.rewrite(raw, R), want, raw)
        private = 'desktop logg' + 'ed out via desktop-' + 'sleep want; battery 12 + 3 real ' + 'he' + 'lm lanes'
        self.assertEqual(self.C.rewrite(private, R), 'dedicated GPU allocation; battery 12 + 3 real coding tasks')
        hl, seat = 'h' + 'l', 'lab-' + 'cla' + 'ude'   # task-ledger ids and seat names in prediction notes (11-04)
        for raw, want in (('src: homelab seat ' + seat + ' b70-rig/bench/results/' + hl + '356/c/b1', 'src: b70-rig/bench/results/c/b1'),
                          ('MEASURED slopes (' + hl + '353) + share', 'MEASURED slopes + share'),
                          ('lab notes B70 #2 row, ' + hl.upper() + '283)', 'lab notes B70 #2 row)'),
                          (hl.upper() + '336 ts3: matched', 'ts3: matched'),
                          ('cured after the ' + seat + ' meld: control', 'cured after a review: control'),
                          ('the map (PLAN-MAP-2026-01-01) pulls', 'the map (lab notes) pulls')):
            self.assertEqual(self.C.rewrite(raw, R), want, raw)
        self.assertNotRegex(self.C.rewrite('tags ["' + hl + '356", "n1"]', R), r'(?i)\bhl\d')
        with open(os.path.join(ROOT, 'publish', 'manifest.json')) as f:
            man = json.load(f)
        fixtures = ['tests/test_expert_residency.js', 'tests/test_research_memory.js']
        self.assertEqual(self.C.shipped(fixtures, man), [], 'private recipe integration fixtures must not ship')

    def test_every_home_path_becomes_tilde(self):
        R = self.C.rules({'rewrite': []}, '/home/' + 'someone')
        for raw in ('/home/' + 'someone/m.gguf', '/home/' + 'user/m.gguf', '/Users/' + 'x/m.gguf'):
            self.assertEqual(self.C.rewrite(raw, R), '~/m.gguf', raw)

    def test_run_keeps_all_output_of_a_node_that_exits(self):
        # node writes a full pipe asynchronously and process.exit() cuts it; curate's run must get every line
        js = "for (let i = 0; i < 20000; i++) console.log('line ' + i + ' ' + 'x'.repeat(40)); process.exit(0);"
        out = self.C.run(['node', '-e', js], ROOT)
        lines = out.splitlines()
        self.assertEqual(len(lines), 20000)
        self.assertTrue(lines[-1].startswith('line 19999 '))

    def test_degraded_class_without_a_label(self):
        self.assertEqual(self.C.degraded_class('CUDA OOM at chunk 8192', []), 'out of memory')
        self.assertEqual(self.C.degraded_class('n4 prompt2 slow: 2.1 tok/s', []), 'slowdown (n4 prompt)')
        self.assertEqual(self.C.degraded_class('something else', []), 'degraded')
        self.assertIn('--expert-stats', self.C.degraded_class('run with --expert-stats on', []))

    def test_results_page(self):
        md = self.C.results_md(self.rows, {'boxes': {'b1': {'cpu': {'desc': '1x test CPU'}}}, 'models': {'ok1': {'name': 'Model One'}}},
                               'accuracy text', self.man)
        self.assertIn('| **b1** | 1x test CPU |', md)
        self.assertIn('| b1 | Model One | ik | per lab notes | **11.00** (n4) |', md)
        self.assertIn('zz9 runs (held back)', md)
        self.assertIn('accuracy text', md)

    def test_a_confounded_run_is_not_clean_and_shows_its_caveat(self):
        # r3 (11.00) is the fastest clean ok1 run; a confounded caveat on it (ledger.overlay) hands the pick to r0 (10.00)
        cv = {'r3': {'kind': 'confounded', 'why': 'text paths differ', 'superseded_by': 'r0', 'src': 'x'},
              'r0': {'correct': {'wall_min': {'v': 52.0, 'src': 'kit stamps'}}}}
        rows = [L.overlay(r, cv) for r in self.rows]
        self.assertFalse(self.C.clean(next(r for r in rows if r['id'] == 'r3')))
        self.assertEqual(self.C.best_runs(rows)[('b1', 'ok1')]['id'], 'r0')
        md = self.C.results_md(rows, {'boxes': {'b1': {'cpu': {'desc': '1x test CPU'}}}, 'models': {'ok1': {'name': 'Model One'}}}, 'acc', self.man)
        self.assertIn('| b1 | Model One | ik | per lab notes | **10.00** (n4) |', md)
        line = next(x for x in md.splitlines() if x.startswith('| r3 |'))
        self.assertIn('{confounded: text paths differ; superseded by r0}', line)
        r0 = next(r for r in rows if r['id'] == 'r0')
        self.assertEqual((r0['measured']['wall_min'], r0['measured']['src']['wall_min']), (52.0, 'kit stamps'))
        self.assertNotIn('caveats', r0['measured'], 'a correction alone is no caveat')

    def test_a_run_that_failed_its_quality_gate_is_not_clean(self):
        # r3 (11.00) is the fastest ok1 run; a failed KL gate of its own hands the pick to r0 (10.00); PASS keeps it
        fail = [dict(r, measured=dict(r['measured'], kl_verdict='FAIL')) if r['id'] == 'r3' else r for r in self.rows]
        self.assertFalse(self.C.clean(next(r for r in fail if r['id'] == 'r3')))
        self.assertEqual(self.C.best_runs(fail)[('b1', 'ok1')]['id'], 'r0')
        gate = [dict(r, measured=dict(r['measured'], kl_gate={'verdict': 'FAIL (top-1)'})) if r['id'] == 'r3' else r for r in self.rows]
        self.assertEqual(self.C.best_runs(gate)[('b1', 'ok1')]['id'], 'r0')
        ok = [dict(r, measured=dict(r['measured'], kl_verdict='PASS')) if r['id'] == 'r3' else r for r in self.rows]
        self.assertEqual(self.C.best_runs(ok)[('b1', 'ok1')]['id'], 'r3')

    def test_results_page_names_box_conditions_and_the_runs_under_them(self):
        c = {'id': 'dimm', 'from': '2026-10-12T00:00Z', 'to': '2026-10-13T00:00Z', 'short': 'half the DIMMs', 'what': 'one DIMM out'}
        md = self.C.results_md(self.rows, {'boxes': {'b1': {'cpu': {'desc': '1x test CPU'}, 'conditions': [c]}}, 'models': {'ok1': {'name': 'Model One'}}},
                               'accuracy text', self.man)
        self.assertIn('- **b1**: runs from 2026-10-12T00:00Z to 2026-10-13T00:00Z had half the DIMMs: one DIMM out', md)
        line = lambda rid: next(x for x in md.splitlines() if x.startswith('| %s |' % rid))
        self.assertIn('box: half the DIMMs', line('docs-42-run'))
        self.assertNotIn('box:', line('r3'))

    def test_agent_replay_and_rate_probe_rows_headline_their_totals(self):
        # a replay's decode_tps is a per-request median (writing only): the headline is useful tok/s over all agents
        base = next(r for r in self.rows if r['id'] == 'r3')
        rep = dict(base, id='rep', measured={'outcome': 'ok', 'primary_phase': 'agent', 'agent_tps': {'c1': 32.62},
                                             'decode_tps': {'c1_per_request_median': 68.78}})
        probe = dict(base, id='probe', measured={'outcome': 'ok', 'primary_phase': 'aggregate', 'aggregate_tps': {'c32': 347.5},
                                                 'decode_tps': {'c32_per_stream_median': 10.86}})
        rows = self.rows + [rep, probe]
        self.assertEqual(self.C.headline(rep['measured'])[1], 'agent')
        self.assertFalse(self.C.clean(rep))
        self.assertFalse(self.C.clean(probe))
        self.assertEqual(self.C.best_runs(rows)[('b1', 'ok1')]['id'], 'r3')
        md = self.C.results_md(rows, {'boxes': {'b1': {'cpu': {'desc': '1x test CPU'}}}, 'models': {'ok1': {'name': 'Model One'}}}, 'acc', self.man)
        line = lambda rid: next(x for x in md.splitlines() if x.startswith('| %s |' % rid))
        self.assertIn('**32.62** (useful tok/s over 1 agent, real agent replay; decode median 68.78 (c1_per_request_median))', line('rep'))
        self.assertIn('**347.50** (total decode tok/s over 32 agents, synthetic load', line('probe'))
        self.assertIn('**11.00** (n4)', next(x for x in md.splitlines() if x.startswith('| b1 | Model One |')))


@unittest.skipUnless(os.path.exists(CURATE), 'the publishing tool is not in this copy')
class ResultsBoxesToday(unittest.TestCase):
    """RESULTS.md's box table from build.py's real tables: the current column is the box today (no card that left it, no PMem
    tier given over to other work, no DRAM set of an earlier era), and the era column names what the earlier runs used.
    The Atlas read of a062e5a03b caught droopy listed with 183 GiB, Optane and the RTX 6000 that went to z840 on 12-18."""
    def test_current_column_is_the_box_today(self):
        import curate as C
        import fit_matrix as F
        boxes = F.planner_tables()['boxes']
        rows = [{'id': 'r-' + b, 'box': b, 'model': 'm', 'engine': 'ik', 'when': '2026-12-19T00:00Z', 'measured': {'outcome': 'ok'}}
                for b in boxes]
        md = C.results_md(rows, {'boxes': boxes, 'models': {}}, 'acc', {'runs': {'skip_models': {}}})
        cols = {p[1].strip(' *'): p for p in (x.split('|') for x in md.splitlines() if x.startswith('| **'))}
        self.assertEqual(set(cols), set(boxes))
        self.assertIn('Runs on %d boxes' % len(cols), md)
        one_box = [rows[0], dict(rows[0], id='second-run')]
        subset = C.results_md(one_box, {'boxes': boxes}, 'acc', {'runs': {'skip_models': {}}})
        self.assertIn('Runs on 1 box are recorded', subset)
        changed = 0
        for bk, b in boxes.items():
            now, was = cols[bk][2], cols[bk][3] if len(cols[bk]) > 4 else ''
            for g in b['gpus']:
                if g.get('retired'):
                    changed += 1
                    self.assertNotIn(g['name'], now, '%s: card %s left on %s' % (bk, g['id'], g['retired']['at']))
                    self.assertIn(g['name'], was, bk)
                else:
                    self.assertIn(g['name'], now, bk)
            pm = b.get('pmem') or {}
            if pm.get('retired'):
                changed += 1
                self.assertNotIn('PMem', now, bk)
                self.assertIn('PMem', was, bk)
            old, today = F.v(b['dram']['total_gib']), F.v((b.get('dram_today') or b['dram'])['total_gib'])
            self.assertIn('%.0f GiB DRAM' % today, now, bk)
            if round(old) != round(today):
                changed += 1
                self.assertNotIn('%.0f GiB DRAM' % old, now, bk)
                self.assertIn('%.0f GiB DRAM' % old, was, bk)
        self.assertGreater(changed, 0, 'the real tables hold no moved card or DRAM era: this test reads nothing')


@unittest.skipUnless(os.path.exists(EXPORT), 'the publishing tool is not in this copy')
class Scan(unittest.TestCase):
    def setUp(self):
        # the scan also reads our private repos for commit ids (publish/manifest.json private_commits); these tests are not
        # about them and a fab node has no such repo: point the check at none, so no id is ours
        d = tempfile.mkdtemp(prefix='no-private-commits-')
        self.addCleanup(shutil.rmtree, d)
        with open(os.path.join(d, 'none.json'), 'w') as f:
            json.dump({'private': {}, 'public': {}, 'min_private': 0}, f)
        with open(os.path.join(d, 'no-names.json'), 'w') as f:
            f.write('[]')
        env = mock.patch.dict(os.environ, FITVIZ_PRIVATE_COMMITS=os.path.join(d, 'none.json'), FITVIZ_PRIVATE_NAMES=os.path.join(d, 'no-names.json'))
        env.start()
        self.addCleanup(env.stop)

    def test_scan_reads_gzip_and_refuses_big_files_and_lab_pointers(self):
        d = tempfile.mkdtemp(prefix='scan-')
        self.addCleanup(shutil.rmtree, d)
        term = 'Zebe' + 'dee'   # built at run time so this file never matches its own scan
        terms = os.path.join(d, 'terms.txt')
        with open(terms, 'w') as f:
            f.write(term + '\n')
        planted = os.path.join(d, 'planted')
        os.makedirs(planted)
        with open(os.path.join(planted, 'a.jsonl.gz'), 'wb') as f:
            f.write(gzip.compress(('{"note": "ask %s"}\n' % term.lower()).encode()))
        with open(os.path.join(planted, 'big.txt'), 'w') as f:
            f.write('x' * (L.GIT_FILE_LIMIT + 1))
        with open(os.path.join(planted, 'p.txt'), 'w') as f:
            f.write('see docs/' + '42 and ' + 'hl/' + '314\n')
        with open(os.path.join(planted, 'q.txt'), 'w') as f:
            f.write('copy of ~/.' + 'arc/x\nfrom ' + 'hl' + '256-providers\nsee the seat ' + 'branch b70-rig/x\n')
        with open(os.path.join(planted, 'r.txt'), 'w') as f:
            f.write('"tags": ["full-stack", "hl-' + '332"]\n')
        p = subprocess.run(['bash', os.path.join(ROOT, 'tools', 'export_atlas.sh'), '--scan-only', planted, '--terms', terms],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn('a.jsonl.gz:1: private term', p.stdout)
        self.assertIn('a.jsonl.gz:0: archive file', p.stdout)
        self.assertIn('big.txt:0: file over 1 MiB', p.stdout)
        self.assertIn('p.txt:1: lab notes pointer', p.stdout)
        self.assertIn('p.txt:1: internal id', p.stdout)
        self.assertIn('q.txt:1: lab notes pointer', p.stdout)
        self.assertIn('q.txt:2: internal id', p.stdout)
        self.assertIn('q.txt:3: lab notes pointer', p.stdout)
        self.assertIn('r.txt:1: internal id', p.stdout)

    def test_scan_admits_only_the_manifest_signoff(self):
        with open(os.path.join(ROOT, 'publish', 'manifest.json')) as f:
            signoff = json.load(f)['signoff']
        d = tempfile.mkdtemp(prefix='scan-')
        self.addCleanup(shutil.rmtree, d)
        terms = os.path.join(d, 'terms.txt')
        open(terms, 'w').close()
        planted = os.path.join(d, 'planted')
        os.makedirs(planted)
        with open(os.path.join(planted, 'README.md'), 'w') as f:
            f.write('# x\n\n---\n\n' + signoff + '\n')
        run = lambda: subprocess.run(['bash', os.path.join(ROOT, 'tools', 'export_atlas.sh'), '--scan-only', planted, '--terms', terms],
                                     capture_output=True, text=True)
        self.assertEqual(run().returncode, 0, run().stdout)
        with open(os.path.join(planted, 'README.md'), 'a') as f:
            f.write('written by ' + 'cla' + 'ude\n')
        self.assertEqual(run().returncode, 1)


class Page(unittest.TestCase):
    """build.py writes index.html (no data inside) + page/*.js, each at most 1,000,000 bytes; the scripts rebuild data.json"""
    def test_oversized_containers_split_without_losing_values_or_order(self):
        # Read the pure builder functions without running build.py's input loading and build side effects.
        tree = ast.parse(Path(ROOT, 'build.py').read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'page_assignment_parts']
        scope = {'json': json, 'PAGE_FILE_LIMIT': L.GIT_FILE_LIMIT}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'build.py', 'exec'), scope)
        split = scope['page_assignment_parts']
        row = {'unicode': 'Ω' * (L.GIT_FILE_LIMIT // 24)}
        value = {'rows': [row for _ in range(8)], 'nested': {'quoted"key': row}, 'empty': [], 'false': False, 'null': None}
        before = json.dumps(value)
        parts = split('data', 'window.FIT_DATA', value)
        self.assertEqual(parts, split('data', 'window.FIT_DATA', value), 'deterministic scripts and filenames')
        self.assertEqual(parts[0][0], 'data.js')
        self.assertGreater(len(parts), 1)
        self.assertEqual(len(set(n for n, _ in parts)), len(parts))
        self.assertTrue(all(len(s.encode()) <= L.GIT_FILE_LIMIT for _, s in parts))
        js = "const vm=require('vm'),fs=require('fs'),ctx={window:{}};JSON.parse(fs.readFileSync(0,'utf8')).forEach(s=>vm.runInNewContext(s,ctx));process.stdout.write(JSON.stringify(ctx.window.FIT_DATA));"
        p = subprocess.run(['node', '-e', js], input=json.dumps([s for _, s in parts]), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), value)
        self.assertEqual(json.dumps(value), before, 'builder must not mutate source values')
        scalar = 'x' * L.GIT_FILE_LIMIT
        self.assertGreater(len(split('data', 'window.FIT_DATA', scalar)[0][1].encode()), L.GIT_FILE_LIMIT,
                           'an indivisible scalar remains visible to the existing build refusal, never silently truncated')

    def test_page_parts_rebuild_the_data(self):
        page = os.path.join(ROOT, 'page')
        built, log = builddata.ensure()
        if not built:
            self.skipTest('UNKNOWN: no data.json and build.py did not write one: ' + log)
        with open(os.path.join(ROOT, 'index.html')) as f:
            html = f.read()
        self.assertLess(len(html), 8 << 10, 'index.html holds markup and script tags only')
        srcs = re.findall(r'<script src="([^"]+)"></script>', html)
        self.assertEqual(srcs[0], 'page/data.js')
        # the code scripts come last, in build.py's PAGE_CODE order (src/paths.js joined it with the summit path tracker)
        self.assertEqual(srcs[-3:], ['src/model.js', 'src/paths.js', 'src/app.js'])
        for s in srcs:
            self.assertTrue(os.path.exists(os.path.join(ROOT, s)), s)
            size = os.path.getsize(os.path.join(ROOT, s))
            self.assertLessEqual(size, 1_000_000, '%s: %d bytes, too close to the 1 MiB the Atlas export refuses; split it (build.py PAGE_FILE_LIMIT)' % (s, size))
        js = ("const vm = require('vm'), fs = require('fs'); const ctx = { window: {} };"   # node -e: argv[1:] are the files
              "process.argv.slice(1).forEach(f => vm.runInNewContext(fs.readFileSync(f, 'utf8'), ctx));"
              "process.stdout.write(JSON.stringify(ctx.window.FIT_DATA));")
        p = subprocess.run(['node', '-e', js] + [os.path.join(ROOT, s) for s in srcs if s.startswith('page/')], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(os.path.join(ROOT, 'data.json')) as f:
            self.assertEqual(json.loads(p.stdout), json.load(f), 'the page scripts put back exactly data.json')


if __name__ == '__main__':
    unittest.main()
