"""tools/lineage.py: every Qwen4 and Inkling run row resolves to a lineage node, parents and variants exist, a node's best
single-stream reading never takes a summed or aggregate number, and a variant's repo reaches the node's refs."""
import copy, json, os, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import lineage as LG   # noqa: E402

FAM = os.path.join(ROOT, 'data', 'path-families.json')


def node(nodes, i):
    return next(n for n in nodes if n['id'] == i)


def mutated(edit, model='q4-35b'):
    """a copy of path-families.json with edit(the model's lineage nodes by id, the node list) applied, as a temp path"""
    d = json.load(open(FAM))
    for f in d['families']:
        for m in f.get('models', []):
            if m['id'] == model:
                edit({n['id']: n for n in m['lineage']['nodes']}, m['lineage']['nodes'])
    fd, p = tempfile.mkstemp(suffix='.json')
    with os.fdopen(fd, 'w') as s:
        json.dump(d, s)
    return p


class LineageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes, cls.problems = LG.build(ROOT)

    def test_sound(self):
        self.assertEqual(self.problems, [])

    def test_both_models_carry_a_lineage(self):
        self.assertEqual({n['model'] for n in self.nodes}, {'q4-35b', 'inkling2mini'})
        for model in ('q4-35b', 'inkling2mini'):
            kinds = {n['kind'] for n in self.nodes if n['model'] == model}
            self.assertTrue({'model', 'quant', 'engine', 'fork', 'drafter'} <= kinds, (model, kinds))

    def test_every_row_resolves(self):
        """tooth: drop the ik engine node's match and the ik rows must surface as unresolved"""
        p = mutated(lambda by_id, nodes: by_id['q4-eng-ik'].pop('match'))
        try:
            _, problems = LG.build(ROOT, p)
        finally:
            os.unlink(p)
        self.assertTrue(any('resolves to no engine node' in x and '-ik-' in x for x in problems), problems[:3])

    def test_unknown_parent_is_a_problem(self):
        p = mutated(lambda by_id, nodes: by_id['q4-fork-strata-alesha']['parents'].append('no-such-node'))
        try:
            _, problems = LG.build(ROOT, p)
        finally:
            os.unlink(p)
        self.assertTrue(any("parent 'no-such-node'" in x for x in problems), problems)

    def test_variant_repo_reaches_refs(self):
        self.assertIn('hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF', node(self.nodes, 'q4-gsqrco-iq3s')['refs'])
        self.assertIn('hf:unsloth/Qwen4-35B-A3B-GGUF', node(self.nodes, 'q4-ud-iq4xs')['refs'])

    def test_single_stream_best_never_a_sum(self):
        """the 12-09 fork-blk row carries replay6_sum_per_request 660.5: a sum of per-request rates is no stream's decode"""
        b = node(self.nodes, 'q4-gsqrco-iq3s')['best']['snoopy RTX 3090 Ti']
        self.assertLess(b['decode']['tok_s'], 400)
        self.assertNotIn('sum', b['decode']['key'])
        self.assertNotIn('sum', b.get('aggregate', {}).get('key', ''))

    def test_unmeasured_is_never_borrowed(self):
        n = node(self.nodes, 'q4-ora')
        self.assertFalse(n['measured'])
        self.assertEqual(n['best_line'], 'UNMEASURED')
        self.assertTrue(node(self.nodes, 'q4-fork-ninfer-all')['measured'])

    def test_rows_stay_with_their_quant(self):
        """an IQ3_S row that names the UD shard for its n-gram table is not an UD-IQ4_XS row"""
        rows = LG.run_rows(ROOT, {'qwen4_35b'})
        fam = LG.families(ROOT)
        ud = next(n for _, lin in LG.lineage_models(fam) for n in lin['nodes'] if n['id'] == 'q4-ud-iq4xs')
        iq3 = [r for r in rows if 'gsqrco-iq3s' in r['id']]
        self.assertTrue(iq3)
        self.assertFalse(any(LG.matches(ud, r) for r in iq3))


if __name__ == '__main__':
    unittest.main()
