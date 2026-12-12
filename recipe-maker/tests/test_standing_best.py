"""tools/standing_best.py: the standing best per card against what the card serves (owner 12-12: rely on the best, not the old).
The tooth: a card whose box serves another engine reads DIFFERS (red) and --check exits 1; the standing best running reads MATCH."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import standing_best as SB  # noqa: E402

ENTRY = {'id': 'box-card', 'card': 'box card', 'box': 'box', 'role': 'seat engine', 'metric': 'tok/s',
         'best': {'model': 'm', 'node': 'n-new', 'recipe': 'new engine', 'value': '2x', 'date': '2026-12-11', 'evidence': ['runs/runs.jsonl#r1'], 'src': 'x/README.md:1'},
         'live': {'host': 'box', 'running': r'newengine serve /models/New\b', 'card': r'newengine serve|oldengine'}}
NODES = {'n-new': ('m', {'id': 'n-new', 'state': 'live'}), 'n-dead': ('m', {'id': 'n-dead', 'state': 'dead'})}


class Judge(unittest.TestCase):
    def test_states(self):
        self.assertEqual(SB.judge(ENTRY, ['bash', 'newengine serve /models/New --port 1'])['state'], 'MATCH')
        got = SB.judge(ENTRY, ['oldengine --model /models/Old'])
        self.assertEqual((got['state'], got['running']), ('DIFFERS', 'oldengine --model /models/Old'))
        self.assertEqual(SB.judge(ENTRY, ['bash', 'sshd'])['state'], 'IDLE')
        self.assertEqual(SB.judge(ENTRY, None, 'ssh: timeout')['state'], 'UNREAD')

    def test_one_read_per_host(self):
        calls = []

        def reader(h):
            calls.append(h)
            return ['oldengine x'], None
        rows = SB.standing([ENTRY, dict(ENTRY, id='box-card-2')], reader=reader)
        self.assertEqual(calls, ['box'])
        self.assertEqual([r['state'] for r in rows], ['DIFFERS', 'DIFFERS'])
        self.assertIn('RED box card: runs "oldengine x", standing best n-new', SB.table(rows))

    def test_check_exits_red_on_differs(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'fam.json')
            json.dump({'about': 'x', 'families': [{'id': 'f', 'name': 'F', 'models': [{'id': 'm', 'name': 'M', 'extra': [{'id': 'n-new', 'state': 'live'}]}]}],
                       'standing': {'cards': [dict(ENTRY, best=dict(ENTRY['best'], evidence=['fit-viz n-new']))]}}, open(p, 'w'))
            saved = SB.read_box
            try:
                SB.read_box = lambda h, timeout=25: (['oldengine x'], None)
                self.assertEqual(SB.main(['--families', p, '--check']), 1)
                SB.read_box = lambda h, timeout=25: (['newengine serve /models/New'], None)
                self.assertEqual(SB.main(['--families', p, '--check']), 0)
            finally:
                SB.read_box = saved


class Private(unittest.TestCase):
    """Local process lines never become public labels. An unreadable box is red to --check, never healthy."""

    def test_serving_names_model_and_engine_only(self):
        line = '/app/venv/bin/python /app/venv/bin/newengine serve /models/New --api-key sk-123 --host 192.0.2.9'
        got = SB.judge(ENTRY, [line])
        self.assertEqual((got['state'], got['serving']), ('MATCH', 'm'))
        got = SB.judge(ENTRY, ['/ho' + 'me/someone/bin/oldengine --model /mnt/private/Old'])
        self.assertEqual((got['state'], got['serving']), ('DIFFERS', 'another server'))
        self.assertEqual(SB.judge(ENTRY, ['sshd'])['serving'], 'nothing')
        self.assertEqual(SB.judge(ENTRY, None, 'ssh: connect to host 192.0.2.3 port 22: timeout')['serving'], 'not read')

    def test_unread_is_red_for_check(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'fam.json')
            json.dump({'about': 'x', 'families': [{'id': 'f', 'name': 'F', 'models': [{'id': 'm', 'name': 'M', 'extra': [{'id': 'n-new', 'state': 'live'}]}]}],
                       'standing': {'cards': [dict(ENTRY, best=dict(ENTRY['best'], evidence=['fit-viz n-new']))]}}, open(p, 'w'))
            saved = SB.read_box
            try:
                SB.read_box = lambda h, timeout=25: (None, 'ssh: timeout')
                self.assertEqual(SB.main(['--families', p, '--check']), 1)
            finally:
                SB.read_box = saved


class Holds(unittest.TestCase):
    def test_an_entry_that_does_not_hold_is_named(self):
        bad = SB.problems([dict(ENTRY, best=dict(ENTRY['best'], node='n-gone'))], NODES, run_ids={'r1'})
        self.assertTrue(any('n-gone is not a path tracker node' in p for p in bad), bad)
        bad = SB.problems([dict(ENTRY, best=dict(ENTRY['best'], node='n-dead'))], NODES, run_ids={'r1'})
        self.assertTrue(any('is dead, not a standing best' in p for p in bad), bad)
        bad = SB.problems([ENTRY], NODES, run_ids=set())
        self.assertTrue(any('runs/runs.jsonl#r1 is not a ledger row' in p for p in bad), bad)
        self.assertEqual(SB.problems([ENTRY], NODES, run_ids={'r1'}), [])

    def test_the_repo_standing_holds(self):
        entries, nodes = SB.load()
        self.assertTrue({'snoopy-3090ti', 'odie-b70-c0', 'odie-b70-c1', 'droopy-rtx6000', 'lassie-mi25', 'lassie-cpu'} <= {e['id'] for e in entries})
        self.assertEqual(SB.problems(entries, nodes, SB.ledger_ids(), SB.forecast_ids()), [])


if __name__ == '__main__':
    unittest.main()
