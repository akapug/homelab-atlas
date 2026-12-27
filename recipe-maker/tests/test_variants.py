"""Variants registry (data/variants.json, tools/variants.py): every path node names a variant; a reading a variant lacks is
UNMEASURED, never borrowed; evidence paths and ledger ids exist; the page carries the variant table."""
import copy, json, os, re, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import path_tree  # noqa: E402
import variants as V  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, 'src'))
import ledger as LEDGER  # noqa: E402

FAM = os.path.join(ROOT, 'data', 'path-families.json')


def nodes(out):
    for f in out['families']:
        for m in f['models']:
            for n in m['nodes']:
                yield m, n


class Registry(unittest.TestCase):
    def setUp(self):
        self.reg = V.load()

    def test_the_registry_is_sound(self):
        self.assertEqual(V.validate(self.reg), [])

    def test_every_path_node_with_a_model_resolves_to_a_variant_id(self):
        out = path_tree.build(FAM, ROOT, predict=False)
        idx = V.index(self.reg)
        # a plan's staleness reads today's clock (tests/test_plans.py owns it); every other flag fails here
        self.assertEqual([f for f in out['flags'] if not re.search(r': stale \(\d+ days? since any step update\)$', f)], [])
        n_seen = 0
        for m, n in nodes(out):
            n_seen += 1
            if n['variant']:
                assert n['variant'] in idx and idx[n['variant']][0]['path_model'] == (m['variants_from'] or m['id']), (m['id'], n['id'])
            else:   # a node with no file yet says why, in words; its state is its verdict (an untested idea, or a planned,
                # blocked, caveat or open lead: the node states grew past 'untested' after 11-15 and resolve_node takes the
                # reason in any state), but a kept or live node runs a file, so it must name its variant
                assert n['variant_open'] and n['state'] not in ('kept', 'live'), (m['id'], n['id'], n['state'])
        assert n_seen > 30

    def test_a_node_with_no_resolvable_variant_is_flagged_never_guessed(self):
        with tempfile.TemporaryDirectory() as d:
            fam = {'about': 'x', 'families': [{'id': 'q', 'name': 'Q', 'models': [{'id': 'qfn', 'name': 'QFN', 'extra': [
                {'id': 'no-variant', 'short': 'tried a thing', 'goal': 'smarts', 'state': 'kept'},
                {'id': 'bad-id', 'short': 'x', 'goal': 'smarts', 'variant': 'qfn-nope', 'state': 'kept'},
                {'id': 'wrong-model', 'short': 'x', 'goal': 'smarts', 'variant': 'orn35-q4km', 'state': 'kept'},
                {'id': 'ok', 'short': 'x', 'goal': 'smarts', 'variant': 'qfn-ud-q4kxl', 'state': 'kept'}]},
                # a model that runs another model's files resolves through that model's registry family, never its own
                {'id': 'eq', 'name': 'EQ', 'variants_from': 'qfn', 'extra': [
                    {'id': 'eq-ok', 'short': 'x', 'variant': 'qfn-ud-q4kxl'},
                    {'id': 'eq-wrong', 'short': 'x', 'variant': 'orn35-q4km'}]}]}]}
            p = os.path.join(d, 'fam.json')
            json.dump(fam, open(p, 'w'))
            out = path_tree.build(p, ROOT, predict=False)
            by = {n['id']: n for n in out['families'][0]['models'][0]['nodes']}
            assert by['no-variant']['variant'] is None and 'no variant named' in by['no-variant']['variant_flag']
            assert by['bad-id']['variant'] is None and 'not in the registry' in by['bad-id']['variant_flag']
            assert by['wrong-model']['variant'] is None and 'belongs to family orn35' in by['wrong-model']['variant_flag']
            assert by['ok']['variant'] == 'qfn-ud-q4kxl' and 'variant_flag' not in by['ok']
            assert len([f for f in out['flags'] if f.startswith('qfn/')]) == 3
            eq = {n['id']: n for n in out['families'][0]['models'][1]['nodes']}
            assert eq['eq-ok']['variant'] == 'qfn-ud-q4kxl' and 'variant_flag' not in eq['eq-ok']
            assert eq['eq-wrong']['variant'] is None and 'belongs to family orn35, not model qfn' in eq['eq-wrong']['variant_flag']
            r = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'path_tree.py'), '--families', p, '--out', os.path.join(d, 'o.html'), '--strict', '--no-predict'],
                               capture_output=True, text=True)
            assert r.returncode == 1 and 'FLAG: qfn/no-variant' in r.stderr, (r.returncode, r.stderr)

    def test_a_recipe_maker_node_takes_its_variant_from_its_quant_lever_only_when_one_variant_owns_it(self):
        reg = copy.deepcopy(self.reg)
        node = {'id': 'n', 'levers': ['quant-gsq-iq3xxs']}
        self.assertEqual(V.resolve_node(reg, 'qfn', node), ('qfn-gsq-iq3xxs', None))
        qfn = next(f for f in reg['families'] if f['id'] == 'qfn')
        next(v for v in qfn['variants'] if v['id'] == 'qfn-gsq-iq3s')['levers'] = ['quant-gsq-iq3xxs']
        vid, flag = V.resolve_node(reg, 'qfn', node)
        assert vid is None and 'several variants' in flag

    def test_a_missing_reading_is_unmeasured_and_never_borrowed(self):
        for f in self.reg['families']:
            for v in f['variants']:
                r = V.reading_text(v)
                for k in ('fidelity', 'screen', 'speed'):
                    assert (r[k] == V.UNMEASURED) == (not v.get(k)), (v['id'], k)
                    assert bool(r[k + '_path']) == bool(v.get(k)), (v['id'], k)
        # planted: a family with one measured variant and one bare one; the bare one reads UNMEASURED on all three
        reg = {'families': [{'id': 'f', 'path_model': 'm', 'base': {'name': 'B'}, 'variants': [
            {'id': 'a', 'label': 'A', 'kind': 'quant', 'source': {'repo': 'x/a'}, 'speed': {'tok_s': 50, 'box': 'b', 'metric': 'm', 'path': 'p'}, 'fidelity': {'kl_generated': 0.01, 'reference': 'r', 'path': 'p'}, 'screen': {'verdict': 'PASS', 'path': 'p'}},
            {'id': 'b', 'label': 'B', 'kind': 'quant', 'source': {'repo': 'x/b'}}]}]}
        rows = V.family_rows(reg, reg['families'][0], {}, None)
        assert rows[1]['fidelity'] == rows[1]['screen'] == rows[1]['speed'] == V.UNMEASURED
        assert 'tok/s' in rows[0]['speed']
        # 11-27: a fidelity reading of top-1 agreement alone (no KL) read UNMEASURED beside its own record
        top1 = {'reference': 'the original', 'kl_generated': None, 'top1_generated': 0.9834, 'path': 'p'}
        assert V.reading_text({'fidelity': top1})['fidelity'] == 'top-1 0.9834 vs the original'

    def test_a_weight_edit_names_a_variant_of_its_family_and_a_known_edit_kind(self):
        idx = V.index(self.reg)
        edited = [v for f, v in idx.values() if v.get('edit_of')]
        assert edited and all(not v.get('speed') for v in edited), 'an edit keeps its own speed reading empty until measured'
        for bad_of, bad_kind, want in (('no-such-variant', 'lora', 'is not another variant of the family'), (None, 'retrain', 'edit needs a kind from settings.edit_kinds')):
            reg = copy.deepcopy(self.reg)
            v = next(x for f in reg['families'] for x in f['variants'] if x.get('edit_of'))
            if bad_of:
                v['edit_of'] = bad_of
            v['edit']['kind'] = bad_kind
            assert any(want in x for x in V.validate(reg)), (want, V.validate(reg))

    def test_an_adapter_edit_carries_its_spec_and_is_merged_or_runtime(self):
        # a variant = base + edit spec; Recipe Maker plans from the spec, so each field is present (null = UNKNOWN)
        idx = V.index(self.reg)
        lora = [v for f, v in idx.values() if (v.get('edit') or {}).get('kind') in V.ADAPTER_EDITS]
        assert lora and all(set(V.ADAPTER_SPEC) <= set(v['edit']) for v in lora)
        for mutate, want in ((lambda e: e.pop('alpha'), 'missing alpha'), (lambda e: e.update(apply='compiled'), 'apply (merged | runtime)'),
                             (lambda e: e.update(adapter=None), 'names its adapter')):
            reg = copy.deepcopy(self.reg)
            v = next(x for f in reg['families'] for x in f['variants'] if (x.get('edit') or {}).get('kind') == 'lora')
            mutate(v['edit'])
            assert any(want in x for x in V.validate(reg)), (want, V.validate(reg))
        # an UNKNOWN field (null) is allowed: the spec is honest, not complete
        reg = copy.deepcopy(self.reg)
        next(x for f in reg['families'] for x in f['variants'] if (x.get('edit') or {}).get('kind') == 'lora')['edit']['layers'] = None
        assert V.validate(reg) == [], V.validate(reg)

    def test_a_reading_missing_a_key_is_a_named_flag_not_a_crash(self):
        # 11-26: a screen written as {kind, score, ...} with no verdict made every page build die with a bare KeyError 'verdict'
        reg = copy.deepcopy(self.reg)
        v = reg['families'][0]['variants'][0]
        v['screen'] = {'kind': 'chat role eval', 'score': 9.17, 'path': 'lab notes'}
        v['speed'] = {'tok_s': 50, 'path': 'p'}
        flags = V.validate(reg)
        assert f'{v["id"]}: screen reading lacks verdict (a screen reading carries verdict, path)' in flags, flags
        assert f'{v["id"]}: speed reading lacks box, metric (a speed reading carries tok_s, box, metric, path)' in flags, flags
        # 12-06: two speed readings named a bare path-node id (no data/path-families.json# anchor); validate names the shape
        assert any(x.startswith(f"{v['id']}: speed path 'p' is not a lab file") for x in flags), flags
        assert not any(x.startswith(f"{v['id']}: screen path") for x in flags), flags   # a lab file passes
        r = V.reading_text(v)
        assert r['screen'] == 'INVALID: no verdict' and r['speed'] == 'INVALID: no box, metric', r

    def test_every_reading_points_at_a_result_that_exists(self):
        ledger = {r.get('id') for r in LEDGER.rows(os.path.join(ROOT, 'runs', 'runs.jsonl'))}   # every segment: a row the writer sealed is still in the ledger
        fams = json.load(open(FAM))
        pn = {n['id'] for f in fams['families'] for m in f['models'] for n in m.get('extra', [])}
        for f in self.reg['families']:
            for v in f['variants']:
                for k in ('fidelity', 'screen', 'speed'):
                    if not v.get(k):
                        continue
                    path = v[k]['path']
                    if path.startswith('runs/runs.jsonl#'):
                        assert path.split('#', 1)[1] in ledger, (v['id'], path)
                    elif path.startswith('data/path-families.json#'):
                        assert path.split('#', 1)[1] in pn, (v['id'], path)
                    elif path.startswith('README.md#'):
                        anchors = {re.sub(r'[^a-z0-9 -]', '', h.lower()).replace(' ', '-') for h in re.findall(r'^#+ (.+)$', open(os.path.join(ROOT, 'README.md')).read(), re.M)}
                        assert path.split('#', 1)[1] in anchors, (v['id'], path)
                    else:
                        assert path.startswith(PREFIXES), (v['id'], path)   # a lab results file: not in this repo, read from the lab repo

    def test_the_file_names_no_private_path_or_address(self):
        text = open(os.path.join(ROOT, 'data', 'variants.json')).read()
        for pat in (r'/home/', r'/Users/', r'\b10\.\d+\.\d+\.\d+\b', r'\b192\.168\.', r'\b172\.(1[6-9]|2\d|3[01])\.\d+\.\d+\b'):
            assert not re.search(pat, text), pat

    def test_a_variant_with_a_foreign_base_is_marked_not_ours(self):
        out = path_tree.build(FAM, ROOT, predict=False)
        t = {x['id']: x for x in out['variant_tables']}['glm-other']
        assert t['path_model'] is None and all(r['foreign_base'] for r in t['rows'])

    def test_the_page_carries_the_variant_label_on_nodes_and_a_table_per_family(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'pt.html')
            r = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'path_tree.py'), '--out', out, '--no-predict'], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            html = open(out).read()
            assert '"variant_tables"' in html and '"variant_label": "UD-IQ2_XXS"' in html and 'tag vt' in html


PREFIXES = ('b70-rig/', 'docs/')

if __name__ == '__main__':
    unittest.main()
