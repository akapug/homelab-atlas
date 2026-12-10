'use strict';
// A card that left its box (build.py boxes[].gpus[].retired; lassie's GTX 1080 Ti went to goofy on 12-02): the ledger runs made on
// it still resolve and replay on it, and a plan for today (recipe.today, harvest's candidates; the dense path) leaves it out.
// Run after python3 build.py (it reads data.json and the run ledger).
const assert = require('assert'), fs = require('fs'), path = require('path');
const FM = require('../src/model.js'), L = require('../src/ledger.js');
const data = () => JSON.parse(fs.readFileSync('data.json', 'utf8'));
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok ' + name); };
const mentions = (x, re) => { const out = []; const walk = (y, p) => { if (y && typeof y === 'object') Object.entries(y).forEach(([k, z]) => walk(z, p + '.' + k)); else if (re.test(String(y))) out.push(p); }; walk(x, '$'); return out; };
const runs = L.rows(path.join(__dirname, '..', 'runs', 'runs.jsonl'));

test('lassie lists the 1080 Ti as retired (to goofy, 12-02) and the MI25 at its 12-09 address', () => {
  const g = data().boxes.lassie.gpus, ti = g.find(x => x.id === '1080ti'), mi = g.find(x => x.id === 'mi25');
  assert(ti && ti.retired && ti.retired.to === 'goofy' && ti.retired.at === '2026-12-02', JSON.stringify(ti && ti.retired));
  assert(mi && !mi.retired && mi.pci === '0000:33:00.0', mi && mi.pci);
});

test('a ledger run made on the retired card replays on it; the same recipe planned for today never touches it', () => {
  const rows = runs.filter(r => r.box === 'lassie' && r.recipe && r.recipe.engine === 'ik' && /1080/.test(JSON.stringify(r.recipe)));
  assert(rows.length, 'no lassie ik ledger run names the 1080 Ti');
  const r = rows[rows.length - 1].recipe, own = new Set(mentions(r, /1080/).map(p => p.replace(/^\$/, '')));
  const echo = p => [...own].some(o => p.endsWith(o));   // the recipe's own words (label, waiver) echoed back are not a placement
  const replay = mentions(FM.checkRecipe(data(), r), /1080/).filter(p => !echo(p));
  const today = mentions(FM.checkRecipe(data(), Object.assign({}, r, { today: true })), /1080/).filter(p => !echo(p));
  assert(replay.length > 0, 'the replay no longer sees the card the run used');
  assert.deepStrictEqual(today, [], 'a plan for today placed on the retired card: ' + today.slice(0, 3).join(', '));
});

test('the dense path plans today\'s box: no layer on a retired card (planted on snoopy)', () => {
  const spec = { model: 'planted', arch: 'X', ctx: 4096, kv_type: 'f16', depths: [0, 2048, 4096], kv_layers: [{ f16_bytes_per_token: 4096, window: null, kind: 'full' }, { f16_bytes_per_token: 4096, window: null, kind: 'full' }],
    quants: [{ label: 'Q8_0', engine: 'llamacpp', gpu_only: false, layer_bytes: [2e8, 2e8], output_bytes: 1e8, embd_bytes: 1e8, file_bytes: 6e8 }] };
  const d = data(), r0 = FM.predictDense(d, spec, 'snoopy', spec.quants[0]);
  assert(r0.layers_gpu === 2 && r0.cards.length, JSON.stringify(r0.cards));
  d.boxes.snoopy.gpus.forEach(g => { g.retired = { at: '2026-12-09', to: 'planted' }; });
  const r1 = FM.predictDense(d, spec, 'snoopy', spec.quants[0]);
  assert.strictEqual(r1.layers_gpu, 0, JSON.stringify(r1.cards));
  assert.deepStrictEqual(r1.cards, []);
  const l = FM.predictDense(data(), spec, 'lassie', spec.quants[0]);
  assert(!l.cards.some(c => /1080ti/.test(c.card)), JSON.stringify(l.cards));
});

console.log(passed + ' passed');
