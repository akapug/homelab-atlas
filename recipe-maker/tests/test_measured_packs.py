"""data/measured-packs.json (build.py measured_packs, src/app.js packLines): the packs of a model the planner has no solver for, in the Quality vs
speed chart. A measured number reaches the page unchanged; one worked out from another pack says so"""
import json
import os
import shutil
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import builddata  # noqa: E402


class MeasuredPacks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        built, log = builddata.ensure()
        if not built:
            raise unittest.SkipTest('UNKNOWN: build.py did not write data.json: ' + log)
        with open(os.path.join(ROOT, 'data.json')) as f:
            cls.page = json.load(f)['measured_packs']
        with open(os.path.join(ROOT, 'data', 'measured-packs.json')) as f:
            cls.doc = json.load(f)['series']

    def test_every_number_is_tagged_and_a_measured_one_is_unchanged(self):
        for s, d in zip(self.page, self.doc, strict=True):
            for p, q in zip(s['packs'], d['packs'], strict=True):
                for x in [p['top1']] + p['speeds']:
                    self.assertTrue(x['v'] > 0 and x['tag'] and x['src'], (s['id'], p['pack']))
                given = {int(a): x['v'] for a, x in (q.get('speeds') or {}).items()}
                self.assertEqual({x['agents']: x['v'] for x in p['speeds'] if x['tag'] == 'MEASURED'}, given)
                self.assertEqual(p['top1']['tag'] == 'DERIVED', not q.get('top1'))

    def test_a_mix_is_placed_by_its_kl_and_its_speed_ratio(self):
        packs = {p['pack']: p for s in self.page if s['id'] == 'odie-qwen4-xeserve' for p in s['packs']}
        mix = packs['MixGm20Q8']
        self.assertEqual(mix['top1']['v'], 91.36)   # 89.92 + (0.0284 - 0.01709) / (0.0284 - 0.0075) x (92.58 - 89.92)
        self.assertEqual([(x['agents'], x['v'], x['tag']) for x in mix['speeds']], [(1, 111.8, 'DERIVED'), (12, 301.5, 'DERIVED')])

    def test_drafts_are_a_row_of_their_own(self):
        rows = [(p['form'], x['agents'], x['v']) for s in self.page if s['box'] == 'odie' for p in s['packs'] if p['pack'] == 'XeBit3.6m' for x in p['speeds']]
        self.assertEqual(rows, [(None, 1, 116.5), (None, 12, 312.1), ('drafts on', 1, 152.6)])

    def test_the_mi50_names_the_form_of_each_speed(self):
        s = next(s for s in self.page if s['id'] == 'droopy-qwen4-mi50')
        self.assertEqual([(x['agents'], x['v'], x['form']) for x in s['packs'][0]['speeds']], [(1, 87.6, 'MTP, while heating'), (4, 164.7, 'no MTP, while heating'), (8, 189.0, 'MTP, while heating')])
        self.assertEqual([(p['form'], x['agents'], x['v']) for p in s['packs'][1:] for x in p['speeds']], [('50 W, held ten minutes', 4, 51)])   # held ten minutes (stops from heat after 25 min 45 s)
        self.assertEqual(s['state'], 'measured, not deployed')

    @unittest.skipUnless(shutil.which('node') and os.path.exists(os.path.join(ROOT, 'tools', 'page_vm.js')), 'node not installed, or the public copy')
    def test_the_chart_says_which_speeds_do_not_last(self):
        code = ("const N=require('./tools/page_vm.js').openDir('.');N.app.st.box='droopy';N.app.st.sel=null;N.app.compute();N.app.render();N.open('box');"
                "const h=N.tab('box');console.log(JSON.stringify(['1 agent 87.6, MTP, while heating','4 agents 164.7, no MTP, while heating','8 agents 189.0, MTP, while heating','4 agents 51.0, 50 W, held ten minutes'].map(t=>h.includes('>'+t+'</text>'))));")
        p = subprocess.run(['node', '-e', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        self.assertEqual(json.loads(p.stdout), [True] * 4)

    @unittest.skipUnless(shutil.which('node') and os.path.exists(os.path.join(ROOT, 'tools', 'page_vm.js')), 'node not installed, or the public copy')
    def test_no_label_of_the_packs_covers_another(self):
        code = ("const N=require('./tools/page_vm.js').openDir('.');const o={};for(const b of ['odie','snoopy','droopy']){N.app.st.box=b;N.app.st.sel=null;N.app.compute();N.app.render();N.open('box');"
                "o[b]=[...N.tab('box').matchAll(/<text x=\"([\\d.]+)\" y=\"([\\d.]+)\" class=\"lbl[^>]*>([^<]*)</g)].map(m=>[+m[1],+m[2],m[3]]);}console.log(JSON.stringify(o));")
        p = subprocess.run(['node', '-e', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        for box, texts in json.loads(p.stdout).items():
            packs = [t for t in texts if 'agent' in t[2]]
            self.assertTrue(packs, box)
            for a in packs:
                for b in texts:
                    if a is not b and abs(a[1] - b[1]) < 12:   # 5 px a letter is under any real width
                        self.assertFalse(a[0] < b[0] + 5 * len(b[2]) and b[0] < a[0] + 5 * len(a[2]), (box, a, b))

    @unittest.skipUnless(shutil.which('node') and os.path.exists(os.path.join(ROOT, 'tools', 'page_vm.js')), 'node not installed, or the public copy')
    def test_a_new_visitor_sees_the_model_we_serve(self):
        code = ("const P=require('./tools/page_vm.js').openDir('.'),h=P.html();"
                "console.log(JSON.stringify([P.app.st.box,h.includes('>Qwen4-35B-A3B, 1 agent</text>'),h.includes('>Qwen4-35B-A3B, 12 agents together</text>'),h.includes('>Qwen4-35B-A3B, 1 agent, drafts on</text>'),(h.match(/data-k=\"mp\"/g)||[]).length]))")
        p = subprocess.run(['node', '-e', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        self.assertEqual(json.loads(p.stdout), ['odie', True, True, True, sum(len(x['speeds']) for s in self.page if s['box'] == 'odie' for x in s['packs'])])


if __name__ == '__main__':
    unittest.main()
