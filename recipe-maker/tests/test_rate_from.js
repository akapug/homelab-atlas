'use strict';
// A recipe on an engine with no rate model of its own (build.py engines[e].rate_from) is timed by the engine it names, but only
// for the terms the two share: mainline llama.cpp borrows ik_llama.cpp's model on the same recipe, and takes its own value for
// every term engines.llamacpp.rate_own lists (the -ts layer split, the bench-line host, its VRAM margin, no draft fit).
// Before 12-19 a llamacpp recipe was UNMODELLED, so the Recipe Maker's llama.cpp rows carried no speed and an ik row ranked
// first for Nemotron-Labs Cascade-3, whose architecture ik cannot read; and snoopy's 3090 Ti listed no llamacpp engine though
// llama.cpp 858a5fe92c (CUDA build-c128) ran NemoChonk Nano there on 12-19. From 12-19 (cdfcfa4a2f) to the rate_own fix the
// borrow took every ik term, so the 22 lassie ml- runs (-ngl 99 -sm layer -ts a/b over the GTX 1080 Ti and the MI25) were priced
// with the MI25's layers as DRAM experts on 8 CPU threads: 18.17 tok/s against 60.4 measured (report.js --accuracy: lassie/orn35/
// llamacpp n 22, median |err| 56.8 %, bias -56.8 %), and their VRAM peak carried ik's margin. Run after python3 build.py.
const assert = require('assert'), fs = require('fs');
const FM = require('../src/model.js');
const data = () => { const d = JSON.parse(fs.readFileSync('data.json', 'utf8')); FM.applyCal(d); return d; };
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok ' + name); };

// the shape of the ledger's lassie-orn35-q4km-ml-a416 (llama-bench, CUDA0 GTX 1080 Ti + Vulkan RADV MI25, -sm layer -ts 4/16, -ngl 99)
const split416 = () => ({ id: 'fixture-lassie-orn35-ml-416', box: 'lassie', model: 'orn35', engine: 'llamacpp', engine_build: '7790a92',
  store: { split: false, types: ['q4_K', 'q6_K'], hot_type: 'q4_K', cold_type: 'q4_K' }, lowbit_share: 0, rtr: false, ub: 512, draft: false,
  banks_gib: 4, threads: 8, files: [{ path: 'models/Ornith-1.5-35B-Q4_K_M.gguf', holds: 'experts + non-experts', access: 'loaded' }],
  knobs: { draft: false, split_ts: '4/16' } });

test('snoopy\'s 3090 Ti lists mainline llama.cpp', () => {
  const g = data().boxes.snoopy.gpus.find(x => x.id === '3090ti');
  assert(g.engines.includes('llamacpp'), JSON.stringify(g.engines));
});

test('a llamacpp recipe borrows only the shared ik terms on the same placement, and says so', () => {
  const d = data(), r = { box: 'snoopy', model: 'orn35', engine: 'ik', store: { split: false, types: ['q4_K'] }, rtr: false, draft: false, threads: 16, files: [], today: true };
  const ik = FM.predictRecipe(d, r);
  assert.strictEqual(ik.status, 'PREDICTED', 'precondition: the ik recipe plans (' + ik.why + ')');
  const lc = FM.predictRecipe(d, Object.assign({}, r, { engine: 'llamacpp' }));
  assert.strictEqual(lc.status, 'PREDICTED', lc.why);
  // experts on the CPU: the lender's host stays (shared); the VRAM llama.cpp keeps free is its own (pinned layers: llamacpp_ngl
  // 0.626 GiB, ik_gguf 0.625), so the speed is ik's within the one-bank change that 1 MB of margin can make
  assert(lc.ms_per_token.cpu > 0, 'precondition: experts on the CPU (' + JSON.stringify(lc.ms_per_token) + ')');
  assert.strictEqual(lc.ms_per_token.host, ik.ms_per_token.host);
  assert.strictEqual(ik.vram_margin.key, 'ik_gguf');
  assert.strictEqual(lc.vram_margin.key, 'llamacpp_ngl');
  assert(Math.abs(lc.decode_tps_nodraft / ik.decode_tps_nodraft - 1) < 0.005, lc.decode_tps_nodraft + ' vs ' + ik.decode_tps_nodraft);
  // a recipe that leaves the fit to llama.cpp (--fit on) keeps its fit target free instead
  const fit = FM.predictRecipe(d, Object.assign({}, r, { engine: 'llamacpp', knobs: { fit: 'on' } }));
  assert.strictEqual(fit.vram_margin.key, 'llamacpp_fit');
  assert.strictEqual(lc.rate_from, 'ik');
  assert(lc.assumptions.some(a => /llamacpp has no rate model of its own: the ik model/.test(a)), JSON.stringify(lc.assumptions));
});

test('a mainline llama.cpp -ts layer split puts each card\'s layers on it: nothing on the host', () => {
  const d = data(), p = FM.predictRecipe(d, split416());
  assert.strictEqual(p.status, 'PREDICTED', p.why);
  const ids = p.tiers.map(t => t.id);
  assert(!ids.includes('dram'), 'experts priced on the host: ' + JSON.stringify(p.tiers));
  assert.strictEqual(p.ms_per_token.cpu, 0, JSON.stringify(p.ms_per_token));
  // llama.cpp -sm layer: layer il on the first card whose cumulative -ts share exceeds il / (n_layer + 1): 9 of 40 on the 1080 Ti
  const g0 = p.tiers.find(t => t.id === 'gpu0'), g1 = p.tiers.find(t => t.id === 'gpu1');
  assert(g0 && g1 && g1.experts_gib > 3 * g0.experts_gib, 'the MI25 holds its 31 layers: ' + JSON.stringify(p.tiers));
  // llama.cpp 7790a9231d: block il on the card whose cumulative -ts share first exceeds il / (block_count 41 + 1): 9 of 40 on the 1080 Ti
  assert(p.assumptions.some(a => /-ts 4\/16 \(1080ti 9, mi25 31 of 40 MoE layers, 41 blocks\)/.test(a)), JSON.stringify(p.assumptions));
  // 8/14 puts 16 layers on the 1080 Ti (il < 42 x 8/22): more experts than the lender's first card holds beside every non-expert
  // weight and the KV, so it is UNMODELLED and says why (lassie ml-e814 and its 8/14 siblings)
  const p814 = FM.predictRecipe(d, Object.assign(split416(), { banks_gib: 7.3, knobs: { draft: false, split_ts: '8/14' } }));
  assert(/^placement gpu_layers: 16 layers of experts exceed/.test(p814.why || '') || p814.assumptions.some(a => /-ts 8\/14 \(1080ti 16, mi25 24 of 40 MoE layers, 41 blocks\)/.test(a)), p814.why + ' ' + JSON.stringify(p814.assumptions));
});

test('a mainline llama.cpp recipe takes llama.cpp\'s VRAM margin, not ik\'s', () => {
  const d = data(), p = FM.predictRecipe(d, split416());
  assert.strictEqual(p.status, 'PREDICTED', p.why);
  assert(p.vram_margin, 'no vram_margin on the prediction');
  assert.strictEqual(p.vram_margin.key, 'llamacpp_ngl');
  assert.strictEqual(p.vram_margin.src, d.checks.vram_peak.margin.llamacpp_ngl.src);
  const ck = FM.checkRecipe(d, split416()).checks.find(c => c.id === 'vram_peak');
  assert.notStrictEqual(ck.detail, 'no margin or post-warm-up figure', 'the check reads no llama.cpp margin: ' + ck.detail);
});

test('with every expert on a card the host is the llama.cpp bench line\'s, not ik\'s box fit', () => {
  const d = data(), p = FM.predictRecipe(d, split416());
  assert.strictEqual(p.status, 'PREDICTED', p.why);
  assert.strictEqual(+p.ms_per_token.host.toFixed(6), +d.bench.gpu.cuda.host_ms.v.toFixed(6), JSON.stringify(p.ms_per_token));
});

test('a draft recipe on mainline llama.cpp has no draft-on prediction (no mainline draft fit)', () => {
  const d = data(), r = Object.assign(split416(), { draft: true, knobs: { draft: true, split_ts: '4/16' } }), p = FM.predictRecipe(d, r);
  assert.strictEqual(p.status, 'PREDICTED', p.why);
  assert.strictEqual(p.decode_tps, null);
  assert(p.decode_tps_nodraft > 0);
  assert(/no mainline llama.cpp draft fit/.test(p.draft_why || ''), p.draft_why);
});

test('the borrow never feeds the lender\'s fits', () => {
  // every fitted term in cal (host, hop, draft tau and beta, decode-fit residuals) names the runs it was fitted on: none ran llama.cpp
  const d = data(), lc = new Set((d.recipes || []).filter(x => (x.recipe || {}).engine === 'llamacpp').map(x => x.run_id));
  assert(lc.size >= 22, 'precondition: the ledger\'s llama.cpp runs (' + lc.size + ')');
  const seen = [];
  const walk = (x, at) => {
    if (!x || typeof x !== 'object') return;
    if (Array.isArray(x)) { x.forEach((y, i) => walk(y, at + '[' + i + ']')); return; }
    Object.keys(x).forEach(k => {
      if ((k === 'runs' || k === 'train' || /_runs$/.test(k)) && Array.isArray(x[k])) x[k].forEach(id => { seen.push(id); assert(!lc.has(typeof id === 'object' ? id.id : id), at + '.' + k + ' fitted on llama.cpp run ' + JSON.stringify(id)); });
      walk(x[k], at + '.' + k);
    });
  };
  walk(d.cal, 'cal');
  assert(seen.length > 0, 'the walk read no fitted run ids: the guard saw nothing');
});

test('an engine with no rate_from stays unmodelled', () => {
  const d = data(), r = { box: 'snoopy', model: 'orn35', engine: 'ninfer', store: { split: false, types: ['q4_K'] }, rtr: false, draft: false, threads: 16, files: [], today: true };
  assert.strictEqual(FM.predictRecipe(d, r).status, 'UNMODELLED');
});

console.log(passed + ' passed');
