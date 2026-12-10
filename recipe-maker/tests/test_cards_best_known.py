"""data/cards/*.json best_known: every entry carries a verdict and its record (MEASURED -> path:line, READ -> the card URL);
build.py check_best_known refuses an entry without them. Runs the function from build.py on its own (no build)."""
import ast
import glob
import json
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def checker():
    tree = ast.parse(open(os.path.join(ROOT, 'build.py')).read())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == 'check_best_known') or
            (isinstance(n, ast.Assign) and any(getattr(t, 'id', '') == 'BEST_KNOWN_VERDICTS' for t in n.targets))]
    assert len(keep) == 2, 'build.py defines check_best_known and BEST_KNOWN_VERDICTS'
    ns = {'M': 'MEASURED', 'R': 'READ', '_SRC_LINE': re.compile(r'\S+:\d+'), 'evidence_of': lambda tag, src=None: tag}
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'build.py', 'exec'), ns)
    return ns['check_best_known']


class BestKnown(unittest.TestCase):
    def setUp(self):
        self.check = checker()
        self.cards = {os.path.basename(f): json.load(open(f)) for f in glob.glob(os.path.join(ROOT, 'data', 'cards', '*.json'))}

    def test_qwen4_card_carries_the_promised_entries(self):
        c = self.cards['qwen4-35b.json']
        self.check('qwen4-35b.json', c['best_known'])
        by = {e['id']: e for e in c['best_known']['entries']}
        self.assertEqual(by['quant-b70-int4-twu31']['verdict'], 'avoid')
        self.assertEqual(by['quant-b70-gsqrco-iq2s-sycl']['verdict'], 'use')
        self.assertIn('17/40', by['quant-b70-gsqrco-iq2s-sycl']['value'])
        self.assertIn('11/40', by['quant-3090ti-gsqrco-iq2s']['value'])
        self.assertIn('p 0.109', by['loop-strata-2-steps']['value'])
        self.assertEqual(by['serving-3090ti-drafting-lanes']['verdict'], 'use')
        self.assertIn('102', by['serving-3090ti-drafting-lanes']['value'])
        self.assertEqual(by['serving-3090ti-drafting-lanes']['setting']['max_context_per_slot'], 65536)
        self.assertEqual(by['thinking-off-drafting-lanes']['verdict'], 'avoid')
        self.assertEqual({e['group'] for e in by.values()}, {'sampling', 'thinking', 'quant', 'draft', 'loop', 'serving'})
        for e in by.values():
            if e['tag'] == 'MEASURED':
                self.assertRegex(e['src'], r'results/[^ ]+/README\.md:\d+', e['id'])

    def test_a_measured_entry_without_its_line_is_refused(self):
        bk = json.loads(json.dumps(self.cards['qwen4-35b.json']['best_known']))
        e = next(x for x in bk['entries'] if x['tag'] == 'MEASURED')
        e['src'] = re.sub(r':\d+', '', e['src'])
        with self.assertRaisesRegex(ValueError, 'path:line'):
            self.check('qwen4-35b.json', bk)

    def test_a_verdict_outside_use_avoid_open_is_refused(self):
        bk = json.loads(json.dumps(self.cards['qwen4-35b.json']['best_known']))
        bk['entries'][0]['verdict'] = 'best'
        with self.assertRaisesRegex(ValueError, 'verdict'):
            self.check('qwen4-35b.json', bk)


if __name__ == '__main__':
    unittest.main()
