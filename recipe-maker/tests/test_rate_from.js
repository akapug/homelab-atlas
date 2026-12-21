'use strict';
// A recipe on an engine with no rate model of its own (build.py engines[e].rate_from) is timed by the engine it names, but only
// for the terms the two share: mainline llama.cpp borrows ik_llama.cpp's model on the same recipe, and takes its own value for
// every term engines.llamacpp.rate_own lists (the -ts layer split, the bench-line host, its VRAM margin, no draft fit).
// Before 12-19 a llamacpp recipe was UNMODELLED, so the Recipe Maker's llama.cpp rows carried no speed and an ik row ranked
// first for Nemotron-Labs Cascade-3, whose architecture ik cannot read; and snoopy's 3090 Ti listed no llamacpp engine though
// llama.cpp 858a5fe92c (CUDA build-c128) ran NemoChonk Nano there on 12-19. From 12-19 (cdfcfa4a2f) to the rate_own fix the
// borrow took every ik term, so the 22 lassie ml- runs (-ngl 99 -sm layer -ts a/b over the GTX 1080 Ti and the MI25) were priced
// with the MI25's layers as DRAM experts on 8 CPU threads: 18.17 tok/s against 60.4 measured (report.js --accuracy: lassie/orn35/
// llamacpp n 22, median |err| 56.8 %, bias -56.8 %), and their VRAM peak carried ik's margin. From ae223cb to the per-card split
// the -ts layer split placed only the experts: every non-expert weight and the KV sat on the 1080 Ti, read at its rate, so 8/14
// and 10/12 (16 and 20 layers on the 1080 Ti) did not fit it and stayed UNMODELLED (7 runs), and no KV was read at depth
// (ml-j2616d32k +29 %). Run after python3 build.py.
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

// the shape of the ledger's lassie-orn35-q4km-ml-a1012: -ts 10/12, 20 MoE layers on each card
const split1012 = () => Object.assign(split416(), { id: 'fixture-lassie-orn35-ml-1012', banks_gib: 9.2, knobs: { draft: false, split_ts: '10/12' } });

test('the pre-launch VRAM check uses the limiting -ts card, including in checks-only mode', () => {
  const d = data();
  for (const r of [split416(), split1012()]) {
    const p = FM.predictRecipe(d, r);
    assert.strictEqual(p.status, 'PREDICTED', p.why);
    const worst = p.vram_per_card.slice().sort((a, b) => (a.total_gib - a.post_gib) - (b.total_gib - b.post_gib))[0];
    for (const predict of [true, false]) {
      const c = FM.checkRecipe(d, r, null, { predict });
      assert.strictEqual(c.facts.post_gib, worst.post_gib, r.knobs.split_ts + ': wrong post');
      assert.strictEqual(c.facts.gpu_total, worst.total_gib);
      assert.strictEqual(c.prediction !== null, predict);
    }
  }
  const over = split416(); over.knobs.split_ts = '1/22'; // the MI25 alone cannot hold 38 layers
  const bad = FM.checkRecipe(d, over);
  assert.strictEqual(bad.checks.find(c => c.id === 'vram_peak').status, 'FAIL');
  const unknown = FM.checkRecipe(d, { ...split416(), kv_type: { k: 'q8_0', v: 'q4_0' } });
  assert.strictEqual(unknown.checks.find(c => c.id === 'vram_peak').status, 'UNKNOWN');
  const measured = FM.checkRecipe(d, { ...split416(), vram: { post_warmup_gib: 9, gpu_total_gib: 11 } });
  assert.strictEqual(measured.facts.post_gib, 9);
  assert.strictEqual(measured.facts.gpu_total, 11);
});

test('a -ts split with 20 layers on card 1 prices card 1\'s own non-expert bytes at card 1\'s rate', () => {
  const d = data(), p = FM.predictRecipe(d, split1012()), LB = d.models.orn35.layer_bytes.v;
  // before the per-card split: UNMODELLED, 20 layers of experts exceed the GPU banks (every non-expert weight + KV on the 1080 Ti)
  assert.strictEqual(p.status, 'PREDICTED', p.why);
  const ls = p.layer_split, c1 = ls && ls.cards[1];
  assert(c1 && c1.id === 'mi25', 'no per-card split: ' + JSON.stringify(ls));
  // llama.cpp: blocks 20..40 (the MTP block 40 included) and the output layer on the MI25; its non-experts are blocks 20..39 + the head
  assert.strictEqual(c1.blocks, 21);
  assert.strictEqual(c1.head, true);
  const want = LB.blocks_gib.slice(20).reduce((a, x) => a + x, 0) + LB.head_gib;
  assert(Math.abs(c1.dense_gib - want) < 1e-9, c1.dense_gib + ' vs ' + want);
  // read at the MI25's own rate (its Vulkan bench line), not the 1080 Ti's
  const mi25 = d.bench.gpu['vulkan-radv'].rate_gbs.v;
  assert(Math.abs(c1.read_gbs - mi25) < 1e-6, c1.read_gbs + ' vs ' + mi25);
  assert(Math.abs(c1.dense_ms - want * 2 ** 30 / (mi25 * 1e9) * 1000) < 1e-9);
  // the 1080 Ti reads blocks 0..19, the KV of attention layers 3, 7, 11, 15, 19
  assert.strictEqual(ls.cards[0].blocks, 20);
  assert.strictEqual(ls.cards[0].attn_layers, 5);
  assert(Math.abs(ls.dense_ms - ls.cards.reduce((a, c) => a + c.dense_ms, 0)) < 1e-9);
  // the MI25 holds its experts, non-experts, KV, the MTP block and the logits buffer; the 1080 Ti its own share
  assert(p.vram_per_card && p.vram_per_card.length === 2 && p.vram_per_card.every(x => x.post_gib < x.total_gib), JSON.stringify(p.vram_per_card));
  // the step prices those bytes on the MI25: 0.1 GiB more output head (it sits on the MI25) adds 0.1 GiB at the MI25 line to the
  // GPU time, not at the 1080 Ti rate. Both arms run the MI25 pinned (mi25_dpm high, as the lassie R8 runs recorded): from 111bd46b
  // the MI25 on its auto governor pays its own DPM ramp (rate_own.dpm, tests/test_layer_cost.js), and at this split its share sits
  // mid-ramp (0.626 to 0.639 of the token), so the governor's factor falls as the head grows (x1.284 to x1.215, -0.62 ms) and hides
  // the line this test reads (+0.013 ms in all on auto)
  const pin = () => Object.assign(split1012(), { knobs: { draft: false, split_ts: '10/12', mi25_dpm: 'high' } });
  const pp = FM.predictRecipe(d, pin()), d2 = data();
  d2.models.orn35.layer_bytes.v.head_gib += 0.1;
  const p2 = FM.predictRecipe(d2, pin());
  assert.strictEqual(pp.status, 'PREDICTED', pp.why);
  assert.strictEqual(p2.status, 'PREDICTED', p2.why);
  assert.strictEqual(pp.layer_split.dpm_ms, 0, 'the pinned MI25 pays no governor term');
  // the per-block terms of the split (layer_split.layer_ms) are taken out of both sides
  const added = (p2.ms_per_token.gpu - p2.layer_split.layer_ms) - (pp.ms_per_token.gpu - pp.layer_split.layer_ms), atMi25 = 0.1 * 2 ** 30 / (mi25 * 1e9) * 1000;
  const g0 = d.boxes.lassie.gpus.find(g => g.id === '1080ti'), at1080 = 0.1 * 2 ** 30 / (g0.bw.v * d.assume.gpu_eta.v * 1e9) * 1000;
  assert(Math.abs(added - atMi25) < 1e-6, 'added ' + added.toFixed(4) + ' ms, the MI25 line gives ' + atMi25.toFixed(4) + ', the 1080 Ti ' + at1080.toFixed(4));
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
  // 8/14 puts 16 layers on the 1080 Ti (il < 42 x 8/22): with the non-expert weights and KV of the MI25's blocks on the MI25,
  // the 1080 Ti holds its 16 layers (lassie ml-e814 and its 8/14 siblings ran so)
  const p814 = FM.predictRecipe(d, Object.assign(split416(), { banks_gib: 7.3, knobs: { draft: false, split_ts: '8/14' } }));
  assert.strictEqual(p814.status, 'PREDICTED', p814.why);
  assert(p814.assumptions.some(a => /-ts 8\/14 \(1080ti 16, mi25 24 of 40 MoE layers, 41 blocks\)/.test(a)), JSON.stringify(p814.assumptions));
});

test('KV read at depth: the in-run depth pairs fit kv_eff, a deeper decode is slower, mixed K/V types and several streams are unmodelled', () => {
  const d = data(), p0 = FM.predictRecipe(d, split416()), p32 = FM.predictRecipe(d, Object.assign(split416(), { decode_depth: 32768 }));
  assert.strictEqual(p32.status, 'PREDICTED', p32.why);
  const ke = p32.layer_split.kv_eff;
  assert(ke && ke.tag === 'FIT' && ke.v > 0 && ke.runs.length >= 4, JSON.stringify(ke));
  assert(ke.runs.every(id => /^lassie-orn35-q4km-ml-/.test(id)), JSON.stringify(ke.runs));
  assert(p32.decode_tps < p0.decode_tps, p32.decode_tps + ' vs ' + p0.decode_tps);
  const kvMs = 32768 * p32.layer_split.kv_line_ms_per_token / ke.v;
  assert(Math.abs(p32.layer_split.kv_ms - kvMs) < 1e-9);
  // a q8_0 cache reads 8.5 / 16 of the f16 bytes
  const q8 = FM.predictRecipe(d, Object.assign(split416(), { decode_depth: 32768, kv_type: 'q8_0' }));
  assert(Math.abs(q8.layer_split.kv_ms / p32.layer_split.kv_ms - 8.5 / 16) < 1e-9);
  assert.strictEqual(FM.predictRecipe(d, Object.assign(split416(), { kv_type: { k: 'q8_0', v: 'q4_0' } })).status, 'UNMODELLED');
  assert.strictEqual(FM.predictRecipe(d, Object.assign(split416(), { conditions: { kv_type: 'K q8_0, V q4_0, -fa on' } })).status, 'UNMODELLED');
  assert.strictEqual(FM.predictRecipe(d, Object.assign(split416(), { decode_streams: 4 })).status, 'UNMODELLED');
});

test('the accuracy replay gives a ledger run the depth and streams of its timed phase', () => {
  const ACC = require('../src/accuracy.js'), r = split416();
  assert.strictEqual(ACC.replayRecipe({ recipe: r, measured: { decode_tps: { tg64_d32768: 26.2 } } }).decode_depth, 32800);
  assert.strictEqual(ACC.replayRecipe({ recipe: r, measured: { decode_tps: { tg128: 60.4 } } }).decode_depth, 64);
  const s = ACC.replayRecipe({ recipe: r, measured: { decode_tps: { n4_min: 15 }, depth_tokens_max: { n4: 32368 } } });
  assert.strictEqual(s.decode_streams, 4);
  assert.strictEqual(s.decode_depth, 32368);
  // a recipe that states its own depth keeps it; a phase with no depth leaves the recipe as recorded
  assert.strictEqual(ACC.replayRecipe({ recipe: Object.assign({}, r, { decode_depth: 7 }), measured: { decode_tps: { tg128: 1 } } }).decode_depth, 7);
  assert.strictEqual(ACC.replayRecipe({ recipe: r, measured: { decode_tps: { 'std-n0': 1 } } }), r);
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
  // the first card is the 1080 Ti: its own sm_61 CUDA line (bench.gpu.cuda-sm61), not the RTX 6000's cuda line
  assert.strictEqual(+p.ms_per_token.host.toFixed(6), +d.bench.gpu['cuda-sm61'].host_ms.v.toFixed(6), JSON.stringify(p.ms_per_token));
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
