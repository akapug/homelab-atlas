'use strict';
// A recipe on an engine with no rate model of its own (build.py engines[e].rate_from) is timed by the engine it names:
// mainline llama.cpp borrows ik_llama.cpp's model on the same placement (ESTIMATE). Before 12-19 a llamacpp recipe was
// UNMODELLED, so the Recipe Maker's llama.cpp rows carried no speed and an ik row ranked first for Nemotron-Labs Cascade-3,
// whose architecture ik cannot read; and snoopy's 3090 Ti listed no llamacpp engine though llama.cpp 858a5fe92c (CUDA
// build-c128) ran NemoChonk Nano there on 12-19. Run after python3 build.py (it reads data.json).
const assert = require('assert'), fs = require('fs');
const FM = require('../src/model.js');
const data = () => JSON.parse(fs.readFileSync('data.json', 'utf8'));
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok ' + name); };

test('snoopy\'s 3090 Ti lists mainline llama.cpp', () => {
  const g = data().boxes.snoopy.gpus.find(x => x.id === '3090ti');
  assert(g.engines.includes('llamacpp'), JSON.stringify(g.engines));
});

test('a llamacpp recipe is timed by the ik model on the same placement, and says so', () => {
  const d = data(), r = { box: 'snoopy', model: 'orn35', engine: 'ik', store: { split: false, types: ['q4_K'] }, rtr: false, draft: false, threads: 16, files: [], today: true };
  const ik = FM.predictRecipe(d, r);
  assert.strictEqual(ik.status, 'PREDICTED', 'precondition: the ik recipe plans (' + ik.why + ')');
  const lc = FM.predictRecipe(d, Object.assign({}, r, { engine: 'llamacpp' }));
  assert.strictEqual(lc.status, 'PREDICTED', lc.why);
  assert.strictEqual(lc.decode_tps, ik.decode_tps);
  assert.strictEqual(lc.rate_from, 'ik');
  assert(lc.assumptions.some(a => /llamacpp has no rate model of its own: the ik model/.test(a)), JSON.stringify(lc.assumptions));
});

test('an engine with no rate_from stays unmodelled', () => {
  const d = data(), r = { box: 'snoopy', model: 'orn35', engine: 'ninfer', store: { split: false, types: ['q4_K'] }, rtr: false, draft: false, threads: 16, files: [], today: true };
  assert.strictEqual(FM.predictRecipe(d, r).status, 'UNMODELLED');
});

console.log(passed + ' passed');
