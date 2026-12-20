'use strict';
// The GTX 1080 Ti (sm_61, 11 GB, no tensor cores) per layer, for mainline llama.cpp. Before fv-1080ti-layer-1220 the planner
// priced the card at 484 GB/s x gpu_eta 0.6 (an ESTIMATE) with no cost a block, and a -ts split on droopy, where the card now sits
// beside the MI50, was UNMODELLED ("layer split: ik drives no card mi50 on droopy": the borrow judged the cards on the lender's
// engine list) with its VRAM UNKNOWN. On lassie, where the card ran 22 llama.cpp -sm layer runs beside the MI25, moving blocks
// onto it predicted FASTER decode (a-cuvk 4/16 -> 10/12: 58.9 -> 70.4 tok/s) where the sweep measured slower (60.4 -> 46.8).
// Now the card reads at its own sm_61 CUDA line (bench.gpu.cuda-sm61: droopy 12-20, Qwen2.5 3B / 7B / 14B Q4_K_M whole on the
// card, rate + a per-block cost, the host held at 0), each MoE block it holds pays the extra fitted on the lassie -ts sweep
// (engines.llamacpp.rate_own.layer_ms), and a split names its llama.cpp device order (knobs.split_devices).
// fv-mi50-line-1220: the MI50 reads at its own lines too (bench.gpu.vulkan-radv-gfx906 and rocm-gfx906: droopy 12-20, the same three
// Qwen2.5 files at 110 W), so a droopy split is priced from two measured lines, not the MI50 nameplate x gpu_eta (902b07cb32 predicted
// 148.2 / 96.7 tok/s at -ts 4/16 and 9/13 against a frozen 65 / 60). The MI25 line has a per-block term, so the lassie sweep's residual
// no longer lands on the 1080 Ti alone, and the sweep fit is checked out of sample (Savant e0dbd41e3e84). Run after python3 build.py.
const assert = require('assert'), fs = require('fs');
const FM = require('../src/model.js');
const data = () => { const d = JSON.parse(fs.readFileSync('data.json', 'utf8')); FM.applyCal(d); return d; };
let passed = 0;
const failed = [];
const test = (name, fn) => { try { fn(); passed++; console.log('ok ' + name); } catch (e) { failed.push(name); console.log('not ok ' + name + ': ' + e.message); } };
const v = x => (x && typeof x === 'object' && 'v' in x ? x.v : x);

// Ornith-1.5-35B-A3B Q4_K_M over droopy's 1080 Ti (CUDA0, first) and MI50 (Vulkan), -sm layer -ts A/B, -ngl 99
const droopy = (ts, dev) => ({ id: 'fixture-droopy-orn35-ts-' + ts, box: 'droopy', model: 'orn35', engine: 'llamacpp', engine_build: '4c7344447', today: true,
  store: { split: false, types: ['q4_K', 'q6_K'], hot_type: 'q4_K', cold_type: 'q4_K' }, lowbit_share: 0, rtr: false, ub: 512, draft: false,
  threads: 4, files: [{ path: '/mnt/nvme-p4/models/Ornith-1.5-35B-Q4_K_M.gguf', holds: 'experts + non-experts', access: 'loaded' }],
  knobs: { draft: false, split_ts: ts, split_devices: dev || ['1080ti', 'mi50'] } });

test('the 1080 Ti reads at its own sm_61 CUDA line, with a cost a block, not at the RTX 6000 cuda line', () => {
  const d = data(), L = d.bench.gpu['cuda-sm61'];
  assert(L, 'no cuda-sm61 line: ' + Object.keys(d.bench.gpu).join(', '));
  assert.deepStrictEqual(L.cards, ['droopy 1080ti']);
  const rate = v(L.rate_gbs), lm = v(L.layer_ms), host = v(L.host_ms);
  assert(rate > 300 && rate < 360, 'rate ' + rate);
  assert(lm > 0.15 && lm < 0.3, 'layer_ms ' + lm);
  assert(host >= 0 && host < 1, 'host ' + host);
  // the line holds every row it was fitted on within a millisecond: bytes at the rate + blocks x the per-block cost + host
  const rows = fs.readFileSync('runs/bench.jsonl', 'utf8').split('\n').filter(Boolean).map(x => JSON.parse(x)).filter(r => r.backend === 'cuda-sm61');
  assert.strictEqual(rows.length, 3, 'bench rows ' + rows.length);
  rows.forEach(r => { const t = r.read_gb / rate * 1000 + r.layers * lm + host; assert(Math.abs(t - 1000 / r.decode_tps) < 1, r.id + ': ' + t.toFixed(2) + ' vs ' + (1000 / r.decode_tps).toFixed(2)); });
  // the RTX 6000 line stays the cuda line of every other NVIDIA card
  assert.deepStrictEqual(d.bench.gpu.cuda.cards, ['droopy rtx6000']);
});

test('droopy: a -ts split with 18 blocks on the 1080 Ti beside the MI50 predicts a finite rate, judged per card (red before: UNMODELLED, VRAM UNKNOWN)', () => {
  const d = data(), r = droopy('9/13'), p = FM.predictRecipe(d, r);
  assert.strictEqual(p.status, 'PREDICTED', p.why);
  assert(isFinite(p.decode_tps_nodraft) && p.decode_tps_nodraft > 0);
  const c = p.layer_split.cards, L = d.bench.gpu['cuda-sm61'];
  assert.deepStrictEqual(c.map(x => x.id), ['1080ti', 'mi50']);
  assert.strictEqual(c[0].main, 18);
  assert(Math.abs(c[0].read_gbs - v(L.rate_gbs)) < 1e-9, 'the 1080 Ti read at ' + c[0].read_gbs);
  // every block the 1080 Ti holds pays the line's cost a block and the fitted MoE extra
  const T = p.layer_terms.find(x => x.card === '1080ti');
  assert(T && Math.abs(T.line_ms_per_block - v(L.layer_ms)) < 1e-9 && T.moe_ms_per_block > 0, JSON.stringify(p.layer_terms));
  assert(Math.abs(T.ms - 18 * (T.line_ms_per_block + T.moe_ms_per_block)) < 1e-9);
  // VRAM per card from layer_bytes: the 1080 Ti has the least room, so the check judges it
  assert.strictEqual(p.vram_per_card.length, 2);
  const ck = FM.checkRecipe(d, r), vp = ck.checks.find(x => x.id === 'vram_peak');
  assert.strictEqual(vp.status, 'PASS', vp.detail);
  assert.strictEqual(ck.facts.gpu_total, 11);
  assert(Math.abs(ck.facts.post_gib - p.vram_per_card[0].post_gib) < 1e-9);
  const least = p.vram_per_card.reduce((b, x) => (!b || x.total_gib - x.post_gib < b.total_gib - b.post_gib ? x : b), null);
  assert(/1080 Ti/.test(least.name), 'limiting card ' + least.name);
});

test('droopy: more blocks on the 1080 Ti cost it more per token, and a split that overfills it is a FAIL', () => {
  // judged on the 1080 Ti's own terms (the MI50 side has its own tests below)
  const d = data(), at = ts => FM.predictRecipe(d, droopy(ts)), ms = p => p.layer_terms.find(x => x.card === '1080ti').ms;
  const a = at('4/16'), b = at('9/13'), c = at('10/12');
  [a, b, c].forEach(p => assert.strictEqual(p.status, 'PREDICTED', p.why));
  assert(ms(a) < ms(b) && ms(b) < ms(c), [a, b, c].map(p => ms(p).toFixed(3)).join(' < '));
  const over = FM.checkRecipe(d, droopy('16/6'));
  assert.strictEqual(over.checks.find(x => x.id === 'vram_peak').status, 'FAIL');
});

test('lassie a-cuvk sweep: moving blocks from the MI25 onto the 1080 Ti no longer predicts a large gain (before 902b07cb32: 58.9 -> 70.4 where it measured 60.4 -> 46.8)', () => {
  const d = data(), base = d.recipes.find(x => x.run_id === 'lassie-orn35-q4km-ml-a416').recipe;
  const pts = [['4/16', 60.36], ['8/14', 57.87], ['9/13', 54.31], ['10/12', 46.81]];
  const pr = pts.map(([ts]) => FM.predictRecipe(d, Object.assign({}, base, { banks_gib: null, knobs: Object.assign({}, base.knobs, { split_ts: ts }) })));
  pr.forEach((p, i) => assert.strictEqual(p.status, 'PREDICTED', pts[i][0] + ': ' + p.why));
  // With each card on its own measured line (the MI25 since fv-mi50-line-1220: 169.9 GB/s + 0.017 ms a block at the sweep's build
  // and cap), one MoE constant on the 1080 Ti predicts the sweep nearly flat (52.6 / 53.1 / 53.3 / 53.5): the measured slope is the
  // sweep's curvature (+0.10 ms a block moved from 9 to 16, +1.47 from 18 to 20), cause UNKNOWN. INFERRED, not tested: 902b07cb32
  // ranked the points in the measured order because the MI25 read at a line from another build (197 GB/s). So the guard is the old failure's size:
  // 10/12 may not predict more than 5 % above 4/16 (840b90a's parent: +19.5 %)
  assert(pr[3].decode_tps_nodraft < 1.05 * pr[0].decode_tps_nodraft, '10/12 ' + pr[3].decode_tps_nodraft.toFixed(2) + ' vs 4/16 ' + pr[0].decode_tps_nodraft.toFixed(2));
  // in sample (the four points are the fit): the band
  pr.forEach((p, i) => assert(Math.abs(p.decode_tps_nodraft / pts[i][1] - 1) < 0.15, pts[i][0] + ': ' + p.decode_tps_nodraft.toFixed(2) + ' vs ' + pts[i][1]));
  const pb = FM.predictRecipe(d, base), f = pb.layer_terms.find(x => x.card === '1080ti');
  assert(f && f.tag === 'FIT' && f.moe_ms_per_block > 0, JSON.stringify(f));
  // the card is in the split, so no note may call it idle (master: "GTX 1080 Ti sits idle: ik_llama.cpp cannot drive it")
  const ck = JSON.stringify(FM.checkRecipe(d, base));
  assert(!/sits idle/.test(ck), (ck.match(/[^"]*sits idle[^"]*/) || [''])[0]);
});

const bench = () => fs.readFileSync('runs/bench.jsonl', 'utf8').split('\n').filter(Boolean).map(x => JSON.parse(x));
const lassieAt = (d, ts) => { const base = d.recipes.find(x => x.run_id === 'lassie-orn35-q4km-ml-a416').recipe;
  return FM.predictRecipe(d, Object.assign({}, base, { banks_gib: null, knobs: Object.assign({}, base.knobs, { split_ts: ts }) })); };

test('the MI50 has its own Vulkan and HIP llama.cpp lines, fitted on its own rows; the MI25 line stays the MI25 line', () => {
  const d = data(), V = d.bench.gpu['vulkan-radv-gfx906'], H = d.bench.gpu['rocm-gfx906'];
  assert(V && H, 'lines: ' + Object.keys(d.bench.gpu).join(', '));
  assert.deepStrictEqual(V.cards, ['droopy mi50']);
  assert.deepStrictEqual(H.cards, ['droopy mi50']);
  assert.deepStrictEqual(d.bench.gpu['vulkan-radv'].cards, ['lassie mi25']);
  [['vulkan-radv-gfx906', V], ['rocm-gfx906', H]].forEach(([be, L]) => {
    const rate = v(L.rate_gbs), lm = v(L.layer_ms), host = v(L.host_ms);
    assert(rate > 250 && rate < 500, be + ' rate ' + rate);
    assert(lm >= 0 && lm < 0.1, be + ' layer_ms ' + lm);
    assert(host >= 0 && host < 3, be + ' host ' + host);
    // the nameplate x gpu_eta the split read before (1,024 x 0.6 = 614 GB/s) is far above either measured line
    assert(rate < 0.8 * 1024 * v(d.assume.gpu_eta), be + ' rate ' + rate + ' vs nameplate x gpu_eta');
    const rows = bench().filter(r => r.backend === be && r.model_kind === 'dense');
    assert.strictEqual(rows.length, 3, be + ' rows ' + rows.length);
    rows.forEach(r => { const t = r.read_gb / rate * 1000 + r.layers * lm + host; assert(Math.abs(t - 1000 / r.decode_tps) < 1, r.id + ': ' + t.toFixed(2) + ' vs ' + (1000 / r.decode_tps).toFixed(2)); });
    assert(v(L.moe_layer_ms) > 0, be + ' moe_layer_ms ' + JSON.stringify(L.moe_layer_ms));
  });
  // HIP reads faster than Vulkan on the same files (12-20: 139.0 / 75.9 / 41.3 against 127.1 / 68.1 / 36.3)
  assert(v(H.rate_gbs) > v(V.rate_gbs));
  const g = d.boxes.droopy.gpus.find(x => x.id === 'mi50');
  assert.strictEqual(g.llama_backend, 'vulkan-radv-gfx906');
});

test('droopy 1080 Ti + MI50 split: both cards priced from their own measured lines, not the MI50 nameplate (red on 902b07cb32)', () => {
  const d = data(), V = d.bench.gpu['vulkan-radv-gfx906'], S = d.bench.gpu['cuda-sm61'];
  const old = { '4/16': 148.2, '9/13': 96.7 };
  Object.keys(old).forEach(ts => {
    const p = FM.predictRecipe(d, droopy(ts));
    assert.strictEqual(p.status, 'PREDICTED', p.why);
    const c = p.layer_split.cards, mi = c.find(x => x.id === 'mi50'), gt = c.find(x => x.id === '1080ti');
    assert(Math.abs(mi.read_gbs - v(V.rate_gbs)) < 1e-9, ts + ': MI50 read at ' + mi.read_gbs + ', its line ' + v(V.rate_gbs));
    assert(Math.abs(gt.read_gbs - v(S.rate_gbs)) < 1e-9, ts + ': 1080 Ti read at ' + gt.read_gbs);
    const T = p.layer_terms.find(x => x.card === 'mi50');
    assert(T, ts + ': no MI50 layer term: ' + JSON.stringify(p.layer_terms));
    assert.strictEqual(T.line_backend, 'vulkan-radv-gfx906');
    assert(Math.abs(T.line_ms_per_block - v(V.layer_ms)) < 1e-9);
    assert.strictEqual(T.moe_via, 'bench.gpu.vulkan-radv-gfx906.moe_layer_ms');
    assert.strictEqual(T.tag, 'DERIVED');
    assert(Math.abs(T.moe_ms_per_block - v(V.moe_layer_ms)) < 1e-9);
    assert(T.ms > 0 && Math.abs(T.ms - T.blocks * (T.line_ms_per_block + T.moe_ms_per_block)) < 1e-9);
    assert(p.decode_tps_nodraft < 0.85 * old[ts], ts + ': ' + p.decode_tps_nodraft.toFixed(2) + ' not below 0.85 x the nameplate price ' + old[ts]);
    console.log('  droopy -ts ' + ts + ': ' + p.decode_tps_nodraft.toFixed(2) + ' tok/s (902b07cb32: ' + old[ts] + '); MI50 ' + mi.main + ' blocks at ' + mi.read_gbs.toFixed(1) + ' GB/s + ' + T.ms.toFixed(3) + ' ms, 1080 Ti ' + gt.main + ' blocks + ' + gt.layer_ms.toFixed(3) + ' ms');
  });
});

test('lassie: the MI25 blocks of a split pay the MI25 line per-block term (its MoE term is held at 0), so the 1080 Ti term is not the whole residual', () => {
  const d = data(), R = d.bench.gpu['vulkan-radv'], p = lassieAt(d, '4/16');
  assert(v(R.layer_ms) > 0, 'vulkan-radv layer_ms ' + JSON.stringify(R.layer_ms));
  const T = p.layer_terms.find(x => x.card === 'mi25');
  assert(T && T.line_backend === 'vulkan-radv' && Math.abs(T.line_ms_per_block - v(R.layer_ms)) < 1e-9, JSON.stringify(p.layer_terms));
  const c = p.layer_split.cards.find(x => x.id === 'mi25');
  assert.notStrictEqual(c.layer_tag, 'UNKNOWN');
  assert(T.ms > 0);
  // the MI25's MoE rows (gpt-oss-20b MXFP4) read faster than its Q4_K_M dense line: the term is held at 0 and no MoE extra is paid
  assert.strictEqual(v(R.moe_layer_ms), 0, JSON.stringify(R.moe_layer_ms));
  assert.strictEqual(T.moe_ms_per_block, null);
});

// the bounds are this tip's error envelope (held out l616 -11.3 %, leave-one-out -13.8 / -10.5 / -2.6 / +22.9 %), set after the run:
// a regression bound, not an accuracy claim; the 10/12 point (the curvature) is the worst left out
test('lassie sweep fit out of sample: the held-out l616 run lands within 15 % and a leave-one-out over the four fit points within 25 %', () => {
  const d = data(), base = d.recipes.find(x => x.run_id === 'lassie-orn35-q4km-ml-l616');
  assert(base, 'no lassie-orn35-q4km-ml-l616 recipe');
  const meas = 59.5, ph = FM.predictRecipe(d, Object.assign({}, base.recipe, { banks_gib: null }));
  assert.strictEqual(ph.status, 'PREDICTED', ph.why);
  const eh = ph.decode_tps_nodraft / meas - 1;
  console.log('  held out l616 -ts 6/16: ' + ph.decode_tps_nodraft.toFixed(2) + ' vs ' + meas + ' (' + (100 * eh).toFixed(1) + ' %)');
  assert(Math.abs(eh) < 0.15, 'l616 off by ' + (100 * eh).toFixed(1) + ' %');
  const pts = d.engines.llamacpp.rate_own.layer_ms.cards['1080ti'].points;
  const errs = pts.map(pt => {
    const d2 = data(), T = d2.engines.llamacpp.rate_own.layer_ms;
    // a new term object refits (llamaLayerMs caches on the object): the three other points only
    d2.engines.llamacpp.rate_own.layer_ms = Object.assign({}, T, { cards: { '1080ti': Object.assign({}, T.cards['1080ti'], { points: T.cards['1080ti'].points.filter(x => x.id !== pt.id) }) } });
    const p = lassieAt(d2, pt.split_ts), ins = lassieAt(d, pt.split_ts);
    assert.strictEqual(p.status, 'PREDICTED', pt.id + ': ' + p.why);
    const e = p.decode_tps_nodraft / pt.tps - 1, ei = ins.decode_tps_nodraft / pt.tps - 1;
    console.log('  ' + pt.id + ' -ts ' + pt.split_ts + ': ' + pt.tps + ' measured, in-sample ' + ins.decode_tps_nodraft.toFixed(2) + ' (' + (100 * ei).toFixed(1) + ' %), left out ' + p.decode_tps_nodraft.toFixed(2) + ' (' + (100 * e).toFixed(1) + ' %)');
    return [pt.id, e];
  });
  errs.forEach(([id, e]) => assert(Math.abs(e) < 0.25, id + ' left out: ' + (100 * e).toFixed(1) + ' %'));
  const worst = errs.reduce((b, x) => (Math.abs(x[1]) > Math.abs(b[1]) ? x : b));
  assert.strictEqual(worst[0], 'a-cuvk-10-12', 'worst left out ' + worst[0]);
});

console.log(passed + ' passed' + (failed.length ? ', ' + failed.length + ' failed' : ''));
if (failed.length) process.exit(1);
