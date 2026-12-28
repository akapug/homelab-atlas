"""README.md's planner accuracy table against what `node report.js --accuracy` prints.

lab-notes-13f0's own copy of the accuracy part of the public Atlas checker (project-d355 tools/check_atlas.py --accuracy, which reads this
tree as recipe-maker/): a planner change that moves a row and leaves README.md stale is refused here, at the land, and not at the
public publish (12-20: the publish refused the lassie / Ornith-1.5-35B-A3B / mainline llama.cpp row after a planner lane moved it).
Each cell "P % (N runs, bias B %)" must match the row's box/model/engine in the corresponding report section: column 1 uses the
launch capture or post-hoc prediction, 2 the no-draft lines, 3 today's replay; every first-column line must be in the table, as its
own row or inside a range row ("1.6-43.8 % (2-4 runs each)"). Builds data.json first when it is missing.
Run: python3 -m unittest -v tests/test_readme_accuracy.py (from the repo root).
"""
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELL = re.compile(r'([\d.]+) % \((\d+) runs?, bias ([+-][\d.]+) %\)')
GROUP = re.compile(r'([\d.]+)-([\d.]+) % \((\d+)-(\d+) runs each\)')
LINE = re.compile(r'^\S+\s+(\w+)/\S+\s+n\s+(\d+)\s+median \|err\|\s+([\d.]+) %')


def built():
    if not os.path.exists(os.path.join(ROOT, 'data.json')):
        subprocess.run([sys.executable, 'build.py'], cwd=ROOT, check=True, capture_output=True)


def accuracy_output():
    """through a pipe, as the Atlas checker reads it (check_atlas.py: subprocess.run(..., capture_output=True))"""
    built()
    return subprocess.run(['node', 'report.js', '--accuracy'], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def accuracy_to_file():
    built()
    with tempfile.TemporaryFile('w+') as f:
        subprocess.run(['node', 'report.js', '--accuracy'], cwd=ROOT, check=True, stdout=f, stderr=subprocess.DEVNULL)
        f.seek(0)
        return f.read()


def accuracy_slow_pipe(wait_s=2.0):
    """a reader that lets the pipe fill (64 KiB) before it reads: node then queues the rest, and an exit before it drains loses it"""
    built()
    p = subprocess.Popen(['node', 'report.js', '--accuracy'], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    time.sleep(wait_s)
    out, _ = p.communicate()
    return out


# Translate the reader-facing labels to the ledger keys, not just the box: one box can run both engines.
MODELS = {'GLM-5.3-Flash': 'glm', 'DeepSeek V4.1 Flash': 'v41', 'Ornith-1.5-122B': 'orn122',
          'Ornith-1.5-35B-A3B': 'orn35', 'LLaDA2.1-mini': 'llada21mini'}
ENGINES = {'ik_llama.cpp': 'ik', 'mainline llama.cpp': 'llamacpp', 'one Arc Pro B70': 'llama-dllm-gen'}


def misses(readme: str, out: str):
    """Check the table cells against the report, and the report's primary decode lines against the table."""
    head, _, replay = out.partition("-- the same with today's planner")
    replay = replay.partition('\n-- ')[0]
    sections = [[l for l in head.splitlines() if l.startswith('decode_tps ')],
                [l for l in head.splitlines() if l.startswith('decode_tps_nodraft ')],
                [l for l in replay.splitlines() if l.startswith('decode_tps ')]]
    found, seen, groups = [], set(), []
    for row in readme.splitlines():
        cols = [c.strip() for c in row.strip('|').split('|')]
        if len(cols) != 4 or not (CELL.search(row) or GROUP.search(row)):
            continue
        labels = cols[0].split(',', 2)
        if GROUP.fullmatch(cols[1]):
            groups.append(({b.strip() for b in labels[0].split('/')}, GROUP.fullmatch(cols[1])))
            continue
        if len(labels) != 3:
            found.append('Missing box, model or engine: ' + cols[0])
            continue
        box, model, engine = (s.partition(' (')[0].strip() for s in labels)
        key = '/'.join((box, MODELS.get(model, model), ENGINES.get(engine, engine)))
        for col, lines in zip(cols[1:], sections):
            m = CELL.fullmatch(col)
            if not m:
                continue
            want = re.compile(r'^\S+\s+%s\s+n\s+%s\s+median \|err\|\s+%s %%\s+bias %s %%' % (re.escape(key), m[2], re.escape(m[1]), re.escape(m[3])))
            hit = [l for l in lines if want.search(l)]
            if not hit:
                found.append('README.md accuracy table: "%s" cell "%s" is not what report.js --accuracy prints' % (cols[0][:80], col))
            if lines is sections[0]:
                seen.update(hit)
    for l in sections[0]:
        b, n, err = LINE.match(l).groups() if LINE.match(l) else (None, 0, 0)
        covered = l in seen or any(b in boxes and float(g[1]) <= float(err) <= float(g[2]) and int(g[3]) <= int(n) <= int(g[4]) for boxes, g in groups)
        if not covered:
            found.append('README.md accuracy table: no row for report.js line "%s"' % l.strip())
    return found


class ReadmeAccuracy(unittest.TestCase):
    def test_table_matches_report(self):
        out = accuracy_output()
        self.assertTrue([l for l in out.splitlines() if l.startswith('decode_tps ')], 'report.js --accuracy printed no decode_tps line: ' + out[-400:])
        with open(os.path.join(ROOT, 'README.md')) as f:
            readme = f.read()
        found = misses(readme, out)
        self.assertEqual(found, [], '\n'.join(found))

    def test_same_box_engine_swap_is_caught(self):
        report = ('decode_tps lassie/orn35/ik n 4 median |err| 16.1 % bias +16.1 %\n'
                  'decode_tps lassie/orn35/llamacpp n 16 median |err| 9.5 % bias +0.1 %\n')
        table = ('| lassie, Ornith-1.5-35B-A3B, ik_llama.cpp | 16.1 % (4 runs, bias +16.1 %) | | |\n'
                 '| lassie, Ornith-1.5-35B-A3B, mainline llama.cpp | 9.5 % (16 runs, bias +0.1 %) | | |')
        self.assertEqual(misses(table, report), [])
        swapped = table.replace('ik_llama.cpp', 'swap').replace('mainline llama.cpp', 'ik_llama.cpp').replace('swap', 'mainline llama.cpp')
        self.assertTrue(misses(swapped, report))

    def test_a_stale_row_is_caught(self):
        # the tooth: one cell moved by 0.1 % must be refused
        out = accuracy_output()
        with open(os.path.join(ROOT, 'README.md')) as f:
            readme = f.read()
        m = CELL.search(readme)
        assert m is not None
        stale = readme[:m.start(1)] + '%.1f' % (float(m[1]) + 0.1) + readme[m.end(1):]
        self.assertTrue(misses(stale, out), 'a moved cell passed')


class ReportThroughAPipe(unittest.TestCase):
    """12-20: the Atlas checker read report.js --accuracy through a pipe and went red on 2 of 6 runs of one tree; a dump of what it
    read held 995, 1,894 or 1,895 lines. report.js exits with process.exit() and node writes a
    full pipe asynchronously, so the tail was lost. Tooth: a reader that waits before it reads gets the whole report, every time."""

    def test_a_slow_reader_gets_the_whole_report(self):
        whole = accuracy_to_file()
        self.assertGreater(len(whole.encode()), 65536, 'the report fits in one pipe buffer: this test would not reach the cut')
        for i in range(3):
            got = accuracy_slow_pipe()
            self.assertEqual(len(got.splitlines()), len(whole.splitlines()), 'slow pipe read %d: %d of %d lines' % (i, len(got.splitlines()), len(whole.splitlines())))
            self.assertEqual(strip_clock(got), strip_clock(whole))

    def test_repeated_checks_on_one_tree_agree(self):
        with open(os.path.join(ROOT, 'README.md')) as f:
            readme = f.read()
        verdicts = [tuple(misses(readme, accuracy_output())) for _ in range(5)]
        self.assertEqual(len(set(verdicts)), 1, 'five checks of one tree disagree: %s' % [len(v) for v in verdicts])


def strip_clock(out):
    """the run's own wall time ('(total N ms)') is the one line that differs between two runs"""
    return re.sub(r'\(total \d+ ms\)', '', out)


if __name__ == '__main__':
    unittest.main()
