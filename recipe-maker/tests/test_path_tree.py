"""Path tracker: builds from the real families file and RM paths; negative verdicts keep their evidence."""
import json, os, shutil, subprocess, sys, tempfile, unittest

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
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT, predict=False)
        n = next(n for _, n in nodes(data) if n['id'] == 'odie-cpulane')
        self.assertEqual((n['state'], n['parked']['by']), ('parked', 'owner'))
        with tempfile.TemporaryDirectory() as d:
            fam = json.load(open(os.path.join(ROOT, 'data', 'path-families.json')))
            glm = next(m for f in fam['families'] for m in f['models'] if m.get('rm_path') == 'glm53-batched')
            glm['overlay']['odie-cpulane']['state'] = 'open'
            p = os.path.join(d, 'fam.json')
            json.dump(fam, open(p, 'w'))
            n = next(n for _, n in nodes(path_tree.build(p, ROOT, predict=False)) if n['id'] == 'odie-cpulane')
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
                        self.assertEqual(path_tree.build(p, ROOT, predict=False)['families'][0]['models'][0]['nodes'][0]['state'], 'parked')
                    else:
                        self.assertRaisesRegex(ValueError, 'names who parked it', path_tree.build, p, ROOT, None, False)

    def test_every_state_the_data_uses_has_a_page_glyph_and_renders(self):
        """an enum member joins every table that lists the states: the page template's STATES map must name each state the
        built data uses (an unknown one throws in render), and the written page carries the parked node"""
        import re
        tpl = open(os.path.join(ROOT, 'src', 'path-tree.html')).read()
        m = re.search(r'const STATES=\{(.*?)\};', tpl)
        page_states = set(re.findall(r"'?([\w-]+)'?:\[", m.group(1)))
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT, predict=False)
        used = {n['state'] for _, n in nodes(data)} | {mm['state'] for f in data['families'] for mm in f['models'] if mm['state']}
        self.assertEqual(page_states, set(path_tree.STATES), 'path_tree.STATES and the page STATES map name the same states')
        self.assertLessEqual(used, page_states, 'states with no page glyph: %s' % (used - page_states))
        self.assertIn('parked', page_states)
        for cls in ('.g-parked', '.node.b-parked', '.n.parked', '.g-planned', '.node.b-planned',
                    '.g-config-suspect', '.node.b-config-suspect', '.n.config-suspect'):
            self.assertIn(cls, tpl)
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'pt.html')
            r = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'path_tree.py'), '--out', out, '--no-predict'],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            page = json.loads(re.search(r'const DATA=(.*?);\nconst STATES', open(out).read(), re.S).group(1).replace('<\\/', '</'))
            n = next(n for _, n in nodes(page) if n['id'] == 'odie-cpulane')
            self.assertEqual((n['state'], n['parked']['resume']), ('parked', 'an owner word only; no runs on this node until then'))

    def test_a_record_the_page_cannot_draw_is_a_build_flag(self):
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
            flags = path_tree.build(p, ROOT, predict=False)['flags']
        for want in ("glm53/x-win: state 'win' has no page glyph", 'glm53/x-win: untried is a list of levers, not str',
                     f'glm53/{blocked}: overlay next on a node Recipe Maker calls blocked'):
            self.assertTrue(any(f.startswith(want) for f in flags), (want, flags))
        clean = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT, predict=False)['flags']
        self.assertFalse([f for f in clean if 'page glyph' in f or 'untried is a list' in f or 'overlay next' in f], clean)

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
            out = path_tree.build(p, ROOT, predict=False)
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
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT, predict=False)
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
        data = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT, predict=False)
        models = {m['id']: m for f in data['families'] for m in f['models']}
        self.assertIn('neuron-tracer', models['qfn']['plans'])
        self.assertIn('quant-patching', models['glm53']['plans'])
        target = next(n for n in models['qfn']['nodes'] if n['id'] == 'qfn-odie-mixed-coder')
        self.assertIn('neuron-tracer', target['plans'])
        self.assertIn('planning', data)


    def test_cli_writes_one_self_contained_page(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'pt.html')
            r = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'path_tree.py'), '--out', out],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            html = open(out).read()
            assert '/*DATA*/null' not in html and '"families"' in html


class StandingIsPublicSafe(unittest.TestCase):
    """a live reading holds local evidence; the page takes only state and time from the cache, and a build
    reads no live cache unless one is named (a cross-family read of e71a711, 12-12: the public export must never carry them)"""

    def cache(self, d):
        p = os.path.join(d, 'standing-live.json')
        json.dump({'read_at': '2026-12-12T04:00:00Z', 'rows': [
            {'id': 'snoopy-3090ti', 'state': 'MATCH', 'serving': 'q4-35b on vllm',
             'running': '/ho' + 'me/someone/secret-launcher --api-key sk-planted-123 --host 192.0.2.7'},
            {'id': 'lassie-mi25', 'state': 'UNREAD', 'running': 'ssh: connect to host 192.0.2.6 port 22: timeout'}]}, open(p, 'w'))
        return p

    def test_a_cache_holding_a_cmdline_never_reaches_the_page(self):
        with tempfile.TemporaryDirectory() as d:
            out = path_tree.build(os.path.join(ROOT, 'data', 'path-families.json'), ROOT, predict=False, live_file=self.cache(d))
            text = json.dumps(out)
            for leak in ('secret-launcher', 'sk-planted', '192.0.2', '/ho' + 'me/'):
                self.assertNotIn(leak, text)
            self.assertFalse([r for r in out['standing'] if 'running' in r], 'no standing row carries the process line key')
            row = next(r for r in out['standing'] if r['id'] == 'snoopy-3090ti')
            self.assertEqual((row['state'], row['serving'], row['read_at']), ('MATCH', 'q4-35b', '2026-12-12T04:00:00Z'))

    def test_live_labels_never_copy_wrapper_arguments_or_cache_text(self):
        fam = os.path.join(ROOT, 'data', 'path-families.json')
        entry = path_tree.SB.load(fam)[0][0]
        marker = 'SYNTHETICLOCAL131'
        probe = dict(entry, live={'running': 'newengine serve', 'card': 'oldengine'})
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'live.json')
            for engine, state in [('newengine', 'MATCH'), ('oldengine', 'DIFFERS')]:
                got = path_tree.SB.judge(probe, ['env MODE=' + marker + ' ' + engine + ' serve'])
                self.assertIn(marker, got['running'])  # local evidence still exists
                with open(p, 'w') as f:
                    json.dump({'read_at': marker, 'rows': [dict(got, id=entry['id'], serving='env on ' + marker)]}, f)
                rows, _ = path_tree.standing_table(fam, p)
                self.assertEqual(rows[0]['state'], state)
                self.assertNotIn(marker, json.dumps(rows))
                self.assertNotIn(marker, got['serving'])

    def test_no_cache_is_read_unless_named(self):
        with tempfile.TemporaryDirectory() as d:
            home = os.path.join(d, 'home')
            os.makedirs(os.path.join(home, '.cache', 'fit-viz'))
            shutil.copy(self.cache(d), os.path.join(home, '.cache', 'fit-viz', 'standing-live.json'))
            env = dict(os.environ, HOME=home)
            r = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'path_tree.py'), '--no-predict', '--out', os.path.join(d, 'p.html')],
                               env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            page = open(os.path.join(d, 'p.html')).read()
            self.assertNotIn('2026-12-12T04:00:00Z', page)
            self.assertNotIn('q4-35b on vllm', page, r.stderr)
            self.assertNotIn('secret-launcher', page)

    def test_the_public_copy_ships_what_path_tree_imports(self):
        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        import curate
        man = json.load(open(os.path.join(ROOT, 'publish', 'manifest.json')))
        self.assertEqual(curate.shipped(['tools/standing_best.py'], man), ['tools/standing_best.py'])


if __name__ == '__main__':
    unittest.main()
