"""Recipe trees (tools/path_tree.py): build from the real families file and RM paths; negative verdicts keep their evidence."""
import json, os, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import path_tree  # noqa: E402


def nodes(data):
    for f in data['families']:
        for m in f['models']:
            for n in m['nodes']:
                yield m, n


class PathTree(unittest.TestCase):
    def test_builds_from_the_repo_data(self):
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT)
        assert data['families'] and any(m['rm_path'] for m, _ in nodes(data))
        states = {n['state'] for _, n in nodes(data)}
        # 'planned' is a state the data uses (a path with a plan and no result yet); the set omitted it, so this
        # test failed on the base tree before the dead-state gate was added.
        assert states <= set(path_tree.STATES), states


    def test_rm_verdicts_carry_through(self):
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT)
        for m, n in nodes(data):
            if not n.get('from_rm'):
                continue
            v = n['verdict'] if isinstance(n['verdict'], str) else ''
            rm = json.load(open(os.path.join(ROOT, 'data', 'paths', n['from_rm'] + '.json')))
            src = {x['id']: x['verdict'] for x in rm['nodes']}[n['id']]
            if src['state'] == 'blocked':
                assert n['state'] == 'blocked', n['id']
                assert n['next'].startswith('untried: '), n['id']


    def test_an_rm_park_reaches_the_page_as_parked_with_its_record(self):
        """the owner parked odie-cpulane (11-24): the node is parked on the page, whatever a curated overlay says"""
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT)
        n = next(n for _, n in nodes(data) if n['id'] == 'odie-cpulane')
        self.assertEqual((n['state'], n['parked']['by']), ('parked', 'owner'))
        with tempfile.TemporaryDirectory() as d:
            fam = json.load(open(os.path.join(ROOT, 'data', 'path-families.json')))
            glm = next(m for f in fam['families'] for m in f['models'] if m.get('rm_path') == 'glm53-batched')
            glm['overlay']['odie-cpulane']['state'] = 'open'
            p = os.path.join(d, 'fam.json')
            json.dump(fam, open(p, 'w'))
            n = next(n for _, n in nodes(path_tree.build(p, ROOT)) if n['id'] == 'odie-cpulane')
            self.assertEqual(n['state'], 'parked', 'an overlay may not unpark an owner park')

    def test_a_parked_extra_needs_its_park_record(self):
        rec = {'by': 'owner', 'when': '2026-11-24T04:29Z', 'src': 'meld', 'resume': 'an owner word'}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'fam.json')
            for extra, ok in (({'id': 'e1', 'short': 'x', 'state': 'parked'}, False),
                              ({'id': 'e1', 'short': 'x', 'state': 'parked', 'parked': dict(rec, resume='')}, False),
                              ({'id': 'e1', 'short': 'x', 'state': 'parked', 'parked': rec}, True)):
                json.dump({'about': 'x', 'families': [{'id': 'f', 'name': 'F', 'models': [{'id': 'm', 'name': 'M', 'extra': [extra]}]}]}, open(p, 'w'))
                with self.subTest(extra=extra):
                    if ok:
                        self.assertEqual(path_tree.build(p, ROOT)['families'][0]['models'][0]['nodes'][0]['state'], 'parked')
                    else:
                        self.assertRaisesRegex(ValueError, 'names who parked it', path_tree.build, p, ROOT)

    def test_a_record_that_cannot_stand_is_a_build_flag(self):
        """11-27: an extra node in state 'win' (no glyph), an untried written as a stringified list, and an overlay next on a
        node RM calls blocked all reached master unflagged; each is now a flag naming the node, so --strict fails on it"""
        with tempfile.TemporaryDirectory() as d:
            fam = json.load(open(os.path.join(ROOT, 'data', 'path-families.json')))
            glm = next(m for f in fam['families'] for m in f['models'] if m.get('rm_path') == 'glm53-batched')
            rm = json.load(open(os.path.join(ROOT, 'data', 'paths', 'glm53-batched.json')))
            blocked = next(n['id'] for n in rm['nodes'] if n['verdict']['state'] == 'blocked')
            glm.setdefault('overlay', {}).setdefault(blocked, {})['next'] = 'a curated next'
            glm.setdefault('extra', []).append({'id': 'x-win', 'short': 'x', 'state': 'win', 'untried': "['a', 'b']"})
            p = os.path.join(d, 'fam.json')
            json.dump(fam, open(p, 'w'))
            flags = path_tree.build(p, ROOT)['flags']
        for want in ("glm53/x-win: state 'win' is not one of", 'glm53/x-win: untried is a list of levers, not str',
                     f'glm53/{blocked}: overlay next on a node Recipe Maker calls blocked'):
            self.assertTrue(any(f.startswith(want) for f in flags), (want, flags))
        clean = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT)['flags']
        self.assertFalse([f for f in clean if 'is not one of' in f or 'untried is a list' in f or 'overlay next' in f], clean)

    def test_a_config_suspect_node_is_open_and_names_its_suspect_and_control(self):
        """CONFIG-SUSPECT is not dead: a named setting, template, engine or placement is unproven, and one control run would
        settle it. The tooth: before 12-10 the state had no glyph (a flag), so the router-steer node sat in caveat; now a node in it builds
        clean only when it names both its suspect and its control, and is flagged when either is missing."""
        full = {'suspect': 'greedy turns, regex labels', 'control': 'judge-model labels at the pool temperature'}
        cases = [({'id': 'c1', 'short': 'x', 'state': 'config-suspect', **full}, None),
                 ({'id': 'c2', 'short': 'x', 'state': 'config-suspect', 'suspect': full['suspect']}, 'control'),
                 ({'id': 'c3', 'short': 'x', 'state': 'config-suspect', 'control': full['control']}, 'suspect'),
                 ({'id': 'c4', 'short': 'x', 'state': 'config-suspect', 'suspect': ' ', 'control': ''}, 'suspect, control')]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'fam.json')
            json.dump({'about': 'x', 'families': [{'id': 'f', 'name': 'F', 'models': [
                {'id': 'm', 'name': 'M', 'extra': [c[0] for c in cases]}]}]}, open(p, 'w'))
            out = path_tree.build(p, ROOT)
        got = {n['id']: n for n in out['families'][0]['models'][0]['nodes']}
        for node, missing in cases:
            with self.subTest(node=node['id']):
                self.assertEqual(got[node['id']]['state'], 'config-suspect', 'config-suspect stays open, never demoted')
                mine = [f for f in out['flags'] if f.startswith('m/%s:' % node['id']) and 'config-suspect' in f]
                if missing is None:
                    self.assertEqual(mine, [])
                else:
                    self.assertEqual(len(mine), 1, mine)
                    self.assertIn('missing: ' + missing, mine[0])
        self.assertEqual(got['c1']['control'], full['control'])

    def test_the_router_steer_suspect_settled_by_its_control(self):
        """the Qwen4 router-steer node was config-suspect 12-10 (regex labels, "greedy" turns); its control ran 12-14 (homelab
        q4-router-steer-judge-1214): the node is a caveat and its child a dead end that lists what it ruled out, with no lever left"""
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT)
        by = {n['id']: n for _, n in nodes(data)}
        n, c = by['q4-35b-router-steer-rtx6000-1210'], by['q4-35b-router-steer-judge-rtx6000-1214']
        self.assertEqual(n['state'], 'caveat')
        self.assertEqual(c['state'], 'dead')
        self.assertIn('q4-35b-router-steer-rtx6000-1210', c['parents'])
        self.assertTrue(any('judge labels' in r for r in c['ruled_out']) and any('greedy' in r for r in c['ruled_out']), c['ruled_out'])
        self.assertFalse([f for f in data['flags'] if 'config-suspect' in f], data['flags'])

    def test_a_dead_end_always_lists_its_evidence(self):
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT)
        for _, n in nodes(data):
            if n['state'] == 'dead':
                assert n.get('ruled_out') or n.get('superseded_by'), n['id']


    def test_an_unproven_negative_becomes_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            fam = {'about': 'x', 'families': [{'id': 'f', 'name': 'F', 'models': [
                {'id': 'm', 'name': 'M', 'extra': [{'id': 'e1', 'short': 'tried once', 'state': 'dead'}]}]}]}
            p = os.path.join(d, 'fam.json')
            json.dump(fam, open(p, 'w'))
            data = path_tree.build(p, ROOT)
            n = data['families'][0]['models'][0]['nodes'][0]
            assert n['state'] == 'blocked' and n['next'].startswith('unproven negative')


    def test_a_dead_node_needs_mechanism_ruled_out_and_no_untried_lever(self):
        """The failing tooth: a "dead" node missing any of the three is refused, and a complete one passes.

        The earlier check asked only for ruled_out OR superseded_by, so a node could be called dead with a mechanism
        nobody had measured and levers still open. Each case below is one field short of the bar.
        """
        cases = [
            ({'id': 'e1', 'short': 'no mechanism', 'state': 'dead',
              'ruled_out': ['a'], 'untried': []}, 'blocked'),
            ({'id': 'e2', 'short': 'no ruled_out', 'state': 'dead',
              'mechanism': 'the hop costs 1.2 ms', 'untried': []}, 'blocked'),
            ({'id': 'e3', 'short': 'a lever left', 'state': 'dead',
              'mechanism': 'the hop costs 1.2 ms', 'ruled_out': ['a'], 'untried': ['try a transport']}, 'blocked'),
            ({'id': 'e4', 'short': 'complete', 'state': 'dead',
              'mechanism': 'the hop costs 1.2 ms', 'ruled_out': ['a'], 'untried': []}, 'dead'),
            ({'id': 'e5', 'short': 'superseded', 'state': 'dead', 'superseded_by': 'e4'}, 'dead'),
        ]
        with tempfile.TemporaryDirectory() as d:
            fam = {'about': 'x', 'families': [{'id': 'f', 'name': 'F', 'models': [
                {'id': 'm', 'name': 'M', 'extra': [c[0] for c in cases]}]}]}
            p = os.path.join(d, 'fam.json')
            json.dump(fam, open(p, 'w'))
            data = path_tree.build(p, ROOT)
            got = {n['id']: n['state'] for n in data['families'][0]['models'][0]['nodes']}
            for node, want in cases:
                self.assertEqual(got[node['id']], want,
                                 "%s (%s) must be %s, got %s" % (node['id'], node['short'], want, got[node['id']]))

    def test_plans_bind_to_their_real_models_and_recipe_nodes(self):
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT)
        models = {m['id']: m for f in data['families'] for m in f['models']}
        self.assertIn('neuron-tracer', models['qfn']['plans'])
        self.assertIn('quant-patching', models['glm53']['plans'])
        target = next(n for n in models['qfn']['nodes'] if n['id'] == 'qfn-odie-mixed-coder')
        self.assertIn('neuron-tracer', target['plans'])
        self.assertIn('planning', data)


class Ships(unittest.TestCase):
    def test_the_public_copy_ships_what_path_tree_imports(self):
        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        import curate
        man = json.load(open(os.path.join(ROOT, 'publish', 'manifest.json')))
        self.assertEqual(curate.shipped(['tools/standing_best.py'], man), ['tools/standing_best.py'])


if __name__ == '__main__':
    unittest.main()
