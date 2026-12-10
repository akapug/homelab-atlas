"""Plan integrity and the real frontier CLI; synthetic transitions, no model runs."""
import copy
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import plans
import path_tree

TODAY = date(2026, 11, 17)
CATALOG = {'models': {'m'}, 'nodes': {'m:n'}, 'levers': {'l'}, 'null_searches': {'negative'}}


def fixture():
    return {'schema_version': 1, 'settings': {'stale_after_days': 7}, 'plans': [{
        'id': 'p', 'state': 'open', 'goal': 'test a hypothesis', 'binds': {'models': ['m']},
        'leads': [{'id': 'paper', 'url': 'https://arxiv.org/abs/2403.00745', 'claim': 'a method claim',
                   'cost': 'unmeasured', 'read_level': 'abstract', 'fit': 'unproven here', 'status': 'untested'}],
        'steps': [step('first', [], 'todo'), step('second', ['first'], 'todo')]}]}


def step(ident, needs, state):
    return {'id': ident, 'do': 'measure ' + ident, 'gate': 'fixed pass criterion', 'falsifier': 'named counterexample',
            'needs': needs, 'state': state, 'leads': ['paper'], 'updated': TODAY.isoformat()}


class Plans(unittest.TestCase):
    def test_first_runnable_then_next_after_evidenced_pass(self):
        doc = fixture()
        self.assertEqual(plans.frontier(doc, CATALOG, TODAY)['plans'][0]['frontier']['next']['id'], 'first')
        doc['plans'][0]['steps'][0].update(state='passed', evidence=[{'src': 'results/control.json'}])
        f = plans.frontier(doc, CATALOG, TODAY)
        self.assertEqual(f['flags'], [])
        self.assertEqual(f['plans'][0]['frontier']['next']['id'], 'second')

    def test_running_work_is_not_relaunched_as_new_ready_work(self):
        doc = fixture()
        doc['plans'][0]['steps'][0]['state'] = 'running'
        f = plans.frontier(doc, CATALOG, TODAY)['plans'][0]['frontier']
        self.assertEqual((f['state'], f['next']['id'], f['running']), ('running', 'first', ['first']))

    def test_failure_and_drop_do_not_pass_a_prerequisite(self):
        for state in ('failed', 'dropped'):
            with self.subTest(state=state):
                doc = fixture()
                doc['plans'][0]['steps'][0].update(state=state, evidence=[{'src': 'results/negative.json'}])
                f = plans.frontier(doc, CATALOG, TODAY)['plans'][0]['frontier']
                self.assertEqual(f['state'], 'blocked')
                self.assertIsNone(f['next'])
                self.assertEqual(f['blocked'], [{'step': 'second', 'needs': ['p:first']}])

    def test_evidence_required_for_every_terminal_result(self):
        for state in ('passed', 'failed'):
            for ev in (None, [], [{'src': ''}], [{'src': ' '}], [{'other': 'not evidence'}]):
                with self.subTest(state=state, ev=ev):
                    doc = fixture()
                    doc['plans'][0]['steps'][0].update(state=state, evidence=ev)
                    f = plans.frontier(doc, CATALOG, TODAY)
                    self.assertTrue(any('evidence.src' in x for x in f['flags']))
                    self.assertEqual(f['plans'], [], 'invalid catalogs expose no actionable frontier')

    def test_lead_coverage_read_level_and_result_are_explicit(self):
        for change, fragment in (({'read_level': 'proven'}, 'read level'),
                                 ({'status': 'adopted'}, 'evidence.src'),
                                 ({'url': 'file:paper'}, 'https')):
            doc = fixture()
            doc['plans'][0]['leads'][0].update(change)
            self.assertTrue(any(fragment in x for x in plans.validate(doc, CATALOG, TODAY)))
        doc = fixture()
        for s in doc['plans'][0]['steps']:
            s['leads'] = []
        self.assertIn('p: lead cited by no step: paper', plans.validate(doc, CATALOG, TODAY))
        doc['plans'][0]['steps'][0]['leads'] = ['absent']
        self.assertTrue(any('unknown lead absent' in x for x in plans.validate(doc, CATALOG, TODAY)))

    def test_dangling_and_cyclic_dependencies_fail_closed(self):
        for needs in (['missing'], ['p:missing'], ['second']):
            doc = fixture()
            doc['plans'][0]['steps'][0]['needs'] = needs
            f = plans.frontier(doc, CATALOG, TODAY)
            self.assertTrue(f['flags'])
            self.assertEqual(f['plans'], [])

    def test_cross_plan_dependency_is_resolved_not_guessed(self):
        doc = fixture()
        other = copy.deepcopy(doc['plans'][0])
        other['id'] = 'other'
        other['steps'] = [step('only', ['p:first'], 'todo')]
        doc['plans'].append(other)
        f = plans.frontier(doc, CATALOG, TODAY)
        self.assertEqual(f['flags'], [])
        self.assertEqual(f['plans'][1]['frontier']['state'], 'blocked')
        doc['plans'][0]['steps'][0].update(state='passed', evidence=[{'src': 'results/first.json'}])
        self.assertEqual(plans.frontier(doc, CATALOG, TODAY)['plans'][1]['frontier']['state'], 'ready')

    def test_running_or_passed_requires_prior_gates(self):
        for state in ('running', 'passed'):
            doc = fixture()
            doc['plans'][0]['steps'][1].update(state=state, evidence=[{'src': 'results/second.json'}])
            self.assertTrue(any('unmet prerequisite' in x for x in plans.validate(doc, CATALOG, TODAY)))

    def test_ids_and_catalog_bindings_are_real(self):
        for kind in plans.BIND_KINDS:
            doc = fixture()
            doc['plans'][0]['binds'] = {kind: ['missing']}
            self.assertTrue(any('unknown ' + kind in x for x in plans.validate(doc, CATALOG, TODAY)))
        for level in ('plans', 'steps', 'leads'):
            doc = fixture()
            rows = doc['plans'] if level == 'plans' else doc['plans'][0][level]
            rows.append(copy.deepcopy(rows[0]))
            self.assertTrue(any('duplicate' in x for x in plans.validate(doc, CATALOG, TODAY)))

    def test_staleness_is_configured_and_does_not_hide_the_owed_act(self):
        doc = fixture()
        f = plans.frontier(doc, CATALOG, date(2026, 11, 24))
        self.assertTrue(f['flags'] and f['plans'][0]['frontier']['stale'])
        self.assertEqual(f['plans'][0]['frontier']['next']['id'], 'first')
        doc['settings']['stale_after_days'] = 8
        self.assertEqual(plans.frontier(doc, CATALOG, date(2026, 11, 24))['flags'], [])
        doc['settings']['stale_after_days'] = 0
        self.assertEqual(plans.frontier(doc, CATALOG, date(2027, 1, 1))['flags'], [])
        for bad in (-1, True, 1.5, None):
            doc['settings']['stale_after_days'] = bad
            self.assertTrue(plans.validate(doc, CATALOG, TODAY))

    def test_next_step_age_is_not_the_age_of_an_unrelated_fresh_step(self):
        doc = fixture()
        doc['plans'][0]['steps'][0]['updated'] = '2026-11-10'
        f = plans.frontier(doc, CATALOG, TODAY)
        self.assertEqual(f['plans'][0]['frontier']['age_days'], 0)
        self.assertEqual(f['plans'][0]['frontier']['next_age_days'], 7)
        self.assertIn('step age 7d', plans.text(f))

    def test_dates_and_closed_plan_are_checked(self):
        for value in ('bad', '2026-11-18', None):
            doc = fixture()
            doc['plans'][0]['steps'][0]['updated'] = value
            self.assertTrue(plans.validate(doc, CATALOG, TODAY))
        doc = fixture()
        doc['plans'][0]['state'] = 'closed'
        self.assertTrue(any('active work' in x for x in plans.validate(doc, CATALOG, TODAY)))
        for s in doc['plans'][0]['steps']:
            s['state'] = 'dropped'
        # a close is a decision: without its record (when, why, what reopens it) it is a structural error
        self.assertTrue(any('closed {when, why, reopen}' in x for x in plans.validate(doc, CATALOG, TODAY)))
        doc['plans'][0]['closed'] = {'when': '2026-11-27', 'why': 'stale ten days', 'reopen': ''}
        self.assertTrue(any('closed {when, why, reopen}' in x for x in plans.validate(doc, CATALOG, TODAY)))
        doc['plans'][0]['closed']['reopen'] = 'set state open and a step back to todo'
        self.assertEqual(plans.validate(doc, CATALOG, TODAY), [])
        self.assertEqual(plans.frontier(doc, CATALOG, TODAY)['plans'][0]['frontier']['state'], 'closed')

    def test_private_bindings_are_refused_at_write(self):
        # 12-09: lab result paths, host paths and task ids reached data/plans.json from 12-04 on and were caught only by the
        # heavy export test (test_export PlanPublishing); validate, which check --quick runs, now refuses each shape
        self.assertEqual(plans.validate(fixture(), CATALOG, TODAY), [])
        for text, want in (('see task/' + '12493', 'private task id'), ('rerun job_' + '0123abcd99', 'fab job id'),
                           ('staged at snoopy /' + 'scratch/x', 'host path'), ('homelab b70-' + 'rig/bench/results/x/README.md', 'lab result path')):
            doc = fixture()
            doc['plans'][0]['steps'][0]['do'] = text
            self.assertTrue(any(want in e for e in plans.validate(doc, CATALOG, TODAY)), text)

    def test_an_identifier_the_export_rewrites_is_refused_at_write(self):
        # 12-09: step assistant-prefill-turn-route-shadow-1204 and lead clef-assistant-turn-route-1204 (5689883) met the export's
        # assistant- rule, so the public copy's ids no longer matched their links (PlanPublishing); validate now names such an id
        doc = fixture()
        doc['plans'][0]['steps'][0]['id'] = 'assistant-' + 'planted-step'
        errs = plans.validate(doc, CATALOG, TODAY)
        self.assertTrue(any('would be rewritten by the export rule' in e and 'planted-step' in e for e in errs), errs)
        doc['plans'][0]['steps'][0]['do'] = 'the assistant' + '-shaped prose keeps its words'   # prose (a space) is the rewrite's to fix
        self.assertEqual([e for e in plans.validate(doc, CATALOG, TODAY) if 'prose keeps' in e], [])

    def test_strict_loader_rejects_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'plans.json'
            path.write_text('{"schema_version":1,"schema_version":2}')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                plans.load(path)

    def test_repository_plan_references_remain_valid_as_research_advances(self):
        doc = plans.load(ROOT / 'data/plans.json')
        catalog = path_tree.plan_catalog(str(ROOT / 'data/path-families.json'), str(ROOT))
        self.assertEqual(plans.validate(doc, catalog), [])
        self.assertTrue({'neuron-tracer', 'quant-patching', 'memorilla'} <= {p['id'] for p in doc['plans']})
        # No assertion freezes TODO/untested state: real research must be able to advance.
        lever_catalog = plans.load(ROOT / 'data/behaviour-levers.json')
        negative = next(x for x in lever_catalog['null_searches']
                        if x['id'] == 'qfn-coder-verdict-habit-closed-form-2026-11-14')
        self.assertEqual(negative['next_plan'], 'neuron-tracer')
        self.assertIn('See research plan', negative['next'])

    def test_frontier_cli_is_read_only_deterministic_and_strict(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'must-not-exist.html'
            source = Path(d) / 'plans.json'
            doc = fixture()
            doc['plans'][0]['binds'] = {'models': ['qfn']}
            source.write_text(json.dumps(doc))
            args = [sys.executable, '-I', str(ROOT / 'tools/path_tree.py'), '--frontier', '--strict', '--json',
                    '--plans', str(source), '--as-of', TODAY.isoformat(), '--out', str(out)]
            one = subprocess.run(args, text=True, capture_output=True)
            two = subprocess.run(args, text=True, capture_output=True)
            self.assertEqual(one.returncode, 0, one.stderr)
            self.assertEqual(one.stdout, two.stdout)
            self.assertFalse(out.exists())
            self.assertEqual(len(json.loads(one.stdout)['plans']), 1)
            stale = subprocess.run(args[:-4] + ['--as-of', '2026-11-24'], text=True, capture_output=True)
            self.assertEqual(stale.returncode, 1, stale.stderr)
            self.assertTrue(json.loads(stale.stdout)['flags'])

    def test_frontier_prints_blockers_and_is_not_a_schedule(self):
        doc = fixture()
        doc['plans'][0]['steps'][0].update(state='failed', evidence=[{'src': 'results/negative.json'}])
        text = plans.text(plans.frontier(doc, CATALOG, TODAY))
        self.assertIn('blocked second: p:first', text)
        self.assertIn('failed gates: first', text)
        self.assertNotIn('ready', text)

    def results_root(self, d, readmes):
        root = Path(d) / 'results'
        for name, body in readmes.items():
            (root / name).mkdir(parents=True)
            if body is not None:
                (root / name / 'README.md').write_text(body)
        return root

    def test_results_citations_are_checked_against_the_catalog(self):
        doc = fixture()
        doc['plans'][0]['steps'][0].update(state='passed', evidence=[{'src': 'data/path-families.json#n: summary'}])
        doc['plans'][0]['steps'][1]['state'] = 'running'
        with tempfile.TemporaryDirectory() as d:
            root = self.results_root(d, {
                'a-2026-11-19': '# a\n\nPlan: p:second\n', 'b-2026-11-19': '# b\n\n**Plan:** p:first, p:nope,ghost:first\n',
                'c-2026-11-19': '# c\n\nPlan: none: outside every research plan\n', 'd-2026-11-01': '# d\n', 'e': None})
            cites = plans.result_citations(root)
        self.assertEqual(cites, {'a-2026-11-19': ['p:second'], 'b-2026-11-19': ['p:first', 'p:nope', 'ghost:first']})
        check = plans.crosscheck(doc, CATALOG, cites)
        self.assertEqual(check['unknown'], [{'dir': 'b-2026-11-19', 'ref': 'p:nope'}, {'dir': 'b-2026-11-19', 'ref': 'ghost:first'}])
        self.assertEqual(check['to_flip'], [{'ref': 'p:second', 'state': 'running', 'dirs': ['a-2026-11-19']}])
        self.assertEqual(check['unevidenced'], [])
        doc['plans'][0]['steps'][0]['evidence'] = [{'src': 'results/control.json'}]
        self.assertEqual(plans.crosscheck(doc, CATALOG, cites)['unevidenced'], [{'ref': 'p:first', 'state': 'passed'}])
        doc['plans'][0]['steps'][0]['evidence'] = [{'src': 'see m:n'}]
        self.assertEqual(plans.crosscheck(doc, CATALOG, cites)['unevidenced'], [])

    def test_frontier_cli_fails_strict_on_a_result_citing_an_unknown_step(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / 'plans.json'
            doc = fixture()
            doc['plans'][0]['binds'] = {'models': ['qfn']}
            source.write_text(json.dumps(doc))
            root = self.results_root(d, {'ok-2026-11-19': '# ok\n\nPlan: p:first\n'})
            args = [sys.executable, '-I', str(ROOT / 'tools/path_tree.py'), '--frontier', '--strict', '--plans', str(source),
                    '--as-of', TODAY.isoformat(), '--results-root', str(root)]
            green = subprocess.run(args, text=True, capture_output=True)
            self.assertEqual(green.returncode, 0, green.stdout + green.stderr)
            self.assertIn('flip? p:first is todo, cited by ok-2026-11-19', green.stdout)
            (root / 'bad-2026-11-19').mkdir()
            (root / 'bad-2026-11-19' / 'README.md').write_text('# bad\n\nPlan: p:no-such-step\n')
            red = subprocess.run(args, text=True, capture_output=True)
            self.assertEqual(red.returncode, 1, red.stdout + red.stderr)
            self.assertIn('FLAG: results: bad-2026-11-19 cites unknown plan step p:no-such-step', red.stdout)
            loose = subprocess.run([a for a in args if a != '--strict'], text=True, capture_output=True)
            self.assertEqual(loose.returncode, 0, loose.stderr)
            data = json.loads(subprocess.run(args + ['--json'], text=True, capture_output=True).stdout)
            self.assertEqual(data['results']['unknown'], [{'dir': 'bad-2026-11-19', 'ref': 'p:no-such-step'}])


if __name__ == '__main__':
    unittest.main()
