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
                       'standing': {'cards': [dict(ENTRY, best=dict(ENTRY['best'], evidence=['lab-notes-13f0 n-new']))]}}, open(p, 'w'))
            saved = SB.read_box
            try:
                SB.read_box = lambda h, timeout=25: (['oldengine x'], None)
                self.assertEqual(SB.main(['--families', p, '--check']), 1)
                SB.read_box = lambda h, timeout=25: (['newengine serve /models/New'], None)
                self.assertEqual(SB.main(['--families', p, '--check']), 0)
            finally:
                SB.read_box = saved


class Chosen(unittest.TestCase):
    """odie c0 served XeBit3.6m on purpose from 12-13 and read DIFFERS until 12-15: a recorded choice is not drift. Nothing else is."""
    CHOICE = {'node': 'n-fast', 'recipe': 'the fast tier', 'running': r'newengine serve /models/Fast\b', 'why': '409 tok/s', 'gives_up': 'top-1 0.944',
              'date': '2026-12-15', 'evidence': ['lab-notes-13f0 n-fast'], 'src': 'x/README.md'}
    FAST = 'newengine serve /models/Fast --port 1'

    def test_only_the_recorded_server_is_a_choice(self):
        e = dict(ENTRY, chosen=self.CHOICE)
        self.assertEqual(SB.judge(ENTRY, [self.FAST])['state'], 'DIFFERS')          # no recorded reason: drift, as before
        self.assertEqual(SB.judge(e, [self.FAST])['state'], 'CHOSEN')
        self.assertEqual(SB.judge(e, ['oldengine x'])['state'], 'DIFFERS')           # a third server is still drift
        self.assertEqual(SB.judge(e, ['newengine serve /models/New'])['state'], 'MATCH')
        self.assertEqual(SB.judge(e, ['sshd'])['state'], 'IDLE')
        self.assertEqual(SB.judge(e, None, 'x')['state'], 'UNREAD')
        self.assertEqual(SB.judge(e, ['another thing /models/Fast', 'oldengine x'])['state'], 'DIFFERS')
        text = SB.table(SB.standing([e], reader=lambda h: ([self.FAST], None)))
        self.assertIn('CHOSEN box card: the fast tier, not standing best n-new (2026-12-15): 409 tok/s; gives up: top-1 0.944', text)
        self.assertNotIn('RED', text)

    def test_a_choice_short_of_a_field_is_drift_and_a_problem(self):
        nodes = dict(NODES, **{'n-fast': ('m', {'id': 'n-fast', 'state': 'caveat'})})
        self.assertEqual(SB.problems([dict(ENTRY, chosen=self.CHOICE)], nodes, {'r1'}, set()), [])
        for k in SB.CHOSEN:
            e = dict(ENTRY, chosen={x: v for x, v in self.CHOICE.items() if x != k})
            self.assertEqual(SB.judge(e, [self.FAST])['state'], 'DIFFERS', k)
            self.assertIn('box-card: chosen.%s missing' % k, SB.problems([e], nodes, {'r1'}, set()))
        bad = SB.problems([dict(ENTRY, chosen=dict(self.CHOICE, node='n-dead', running='('))], nodes, {'r1'}, set())
        self.assertTrue(any('chosen.node n-dead is dead' in p for p in bad) and any('chosen.running does not compile' in p for p in bad), bad)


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
                       'standing': {'cards': [dict(ENTRY, best=dict(ENTRY['best'], evidence=['lab-notes-13f0 n-new']))]}}, open(p, 'w'))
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
        self.assertTrue({'snoopy-3090ti', 'odie-b70-c0', 'odie-b70-c1', 'z840-rtx6000', 'lassie-mi25', 'lassie-cpu'} <= {e['id'] for e in entries})
        self.assertEqual(SB.problems(entries, nodes, SB.ledger_ids(), SB.forecast_ids()), [])


if __name__ == '__main__':
    unittest.main()
