'use strict';
// Time per task (src/model.js taskSpeed / taskTime / taskRank, data/task-profiles.json, node report.js --task): Recipe Maker ranks
// serving entries by card-seconds a passing task (turns x (a model turn + tool wait) / pass rate / lanes), not tok/s. Run after
// python3 build.py (it reads data.json, where build.py has read each scaled speed's ratio from its two run rows).
const assert = require('assert'), fs = require('fs'), path = require('path');
const FM = require('../src/model.js');
const data = JSON.parse(fs.readFileSync('data.json', 'utf8'));
const clone = x => JSON.parse(JSON.stringify(x));
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok ' + name); };
const W = 'gen5-pool-draft', POOL = 'pool-1209', OMP = 'omp-ab-1209';
const sample = (d, s) => FM.taskRank(d, W, s).samples[0];
const row = (smp, id) => smp.ranked.find(r => r.entry === id) || smp.fallback.find(r => r.entry === id) || smp.unknown.find(r => r.entry === id);
const P = data.task.workloads[W].samples;

test('Inkling outranks Qwen4 per draft on one B70 at 24 lanes, inside the rates the record READ (checks are data)', () => {
  const s = sample(data, POOL), ink = row(s, 'odie-b70-inkling-vllm-24'), q4 = row(s, 'odie-b70-qwen4-xeserve-24'), q4v = row(s, 'odie-b70-qwen4-vllm-24');
  [ink, q4, q4v].forEach(r => assert.strictEqual(r.status, 'OK', r.entry + ': ' + r.why));
  assert(ink.rank < q4.rank && q4.rank < q4v.rank, [ink.rank, q4.rank, q4v.rank].join(' '));
  assert(ink.tasks_per_hr_card > q4.tasks_per_hr_card);
  assert.strictEqual(s.checks.length, P[POOL].checks.length);
  s.checks.forEach(c => assert.strictEqual(c.status, 'IN', c.entry + ' predicted ' + c.predicted + ' outside [' + c.band + ']'));
});

test('the omp-v3 LoRA ranks below its base per draft, though it writes fewer tokens a turn and its server read more tok/s', () => {
  const s = sample(data, OMP), base = row(s, 'snoopy-qwen4svc-strata-main'), omp = row(s, 'snoopy-qwen4svc-omp-v3');
  assert.strictEqual(omp.status, 'OK', omp.why);
  assert(omp.rank > base.rank && omp.task_s > base.task_s, omp.task_s + ' vs ' + base.task_s);
  assert(omp.out_per_turn < base.out_per_turn, 'fewer tokens a turn');
  assert(omp.turns > base.turns, 'more turns a draft');
  assert(omp.reference.server_tok_s.v > base.reference.server_tok_s.v, 'by tok/s alone the LoRA looks faster: the inversion this rank fixes');
});

test('the rank changes when the measured turns are entered: without them TOK_S_ONLY (listed by tok/s after the ranked rows, never ranked), below base with them', () => {
  const d = clone(data), subj = 'qwen4-35b-omp-v3-lora', saved = d.task.workloads[W].samples[OMP].subjects[subj];
  delete d.task.workloads[W].samples[OMP].subjects[subj];
  let s = sample(d, OMP), omp = row(s, 'snoopy-qwen4svc-omp-v3');
  assert.strictEqual(omp.status, data.task.settings.unknown_label);
  assert(/agent-loop measurement/.test(omp.why) && !s.ranked.some(r => r.entry === omp.entry));
  assert.strictEqual(omp.fallback, data.task.settings.fallback_label);
  assert(s.fallback.some(r => r.entry === omp.entry) && !s.unknown.some(r => r.entry === omp.entry), 'listed once, in the fallback');
  assert.strictEqual(omp.speed.status, 'OK', 'its speed is still known (inherited)');
  assert(s.ranked.some(r => r.entry === 'snoopy-qwen4svc-strata-main'));
  d.task.workloads[W].samples[OMP].subjects[subj] = saved;
  s = sample(d, OMP);
  assert(row(s, 'snoopy-qwen4svc-omp-v3').rank > row(s, 'snoopy-qwen4svc-strata-main').rank);
  assert(!s.fallback.some(r => r.entry === 'snoopy-qwen4svc-omp-v3'));
});

test('tooth: with the base\'s turns the LoRA\'s fewer tokens a turn rank it ABOVE base (the turns, not the label, decide)', () => {
  const d = clone(data), S = d.task.workloads[W].samples[OMP].subjects;
  S['qwen4-35b-omp-v3-lora'].turns_per_task.v = S.qwen4_35b.turns_per_task.v;
  const s = sample(d, OMP);
  assert(row(s, 'snoopy-qwen4svc-omp-v3').rank < row(s, 'snoopy-qwen4svc-strata-main').rank);
});

test('an edited entry inherits its base entry\'s speed (tagged INHERITED), takes quality from its registry variant, never a measured speed', () => {
  const e = FM.taskEntry(data, 'snoopy-qwen4svc-omp-v3'), b = FM.taskEntry(data, e.base);
  const se = FM.taskSpeed(data, e), sb = FM.taskSpeed(data, b);
  assert.strictEqual(se.tag, data.task.settings.inherited_label); assert.strictEqual(se.inherited_from, b.id); assert.strictEqual(sb.tag, 'MEASURED');
  assert.strictEqual(se.s_per_token, sb.s_per_token); assert.strictEqual(se.lanes, sb.lanes);
  const q = row(sample(data, OMP), e.id).quality;
  assert.strictEqual(q.status, 'MEASURED'); assert.strictEqual(q.variant, e.edit.variant);
  const reg = FM.variantFind(data, e.edit.variant);
  assert(reg && reg.v.edit_of === b.variant && reg.v.speed === null, 'the registry keeps the LoRA\'s own speed UNMEASURED');
  // an edited entry with no base speed has no speed: never a neighbour's
  const d = clone(data); d.task.entries.find(x => x.id === b.id).speed = null;
  assert.strictEqual(FM.taskSpeed(d, FM.taskEntry(d, e.id)).status, data.task.settings.unknown_label);
});

test('a scaled speed is its base entry\'s measured speed x the mean of its two run rows\' fields, read at build time (the ABBA ratio)', () => {
  const e = data.task.entries.find(x => x.speed && x.speed.kind === 'scaled');
  assert(e, 'an entry with a scaled speed');
  const files = fs.readdirSync('runs').filter(f => /^runs(\.\d+)?\.jsonl$/.test(f)).map(f => path.join('runs', f));
  const meas = id => { const line = files.map(f => fs.readFileSync(f, 'utf8').split('\n').find(l => l.includes('"id":"' + id + '"'))).find(Boolean); assert(line, 'run row ' + id); return JSON.parse(line).measured; };
  const num = meas(e.speed.num_run), den = meas(e.speed.den_run);
  const rs = e.speed.fields.map(f => { const [h, k] = f.split('.'); return num[h][k] / den[h][k]; });
  assert(Math.abs(e.speed.ratio.v - rs.reduce((a, b) => a + b, 0) / rs.length) < 1e-4); assert.strictEqual(e.speed.ratio.tag, 'MEASURED');
  const sp = FM.taskSpeed(data, e), sb = FM.taskSpeed(data, FM.taskEntry(data, e.speed.base));
  assert.strictEqual(sp.tag, data.task.settings.scaled_label); assert.strictEqual(sb.tag, 'MEASURED');
  assert(Math.abs(sp.s_per_token * e.speed.ratio.v - sb.s_per_token) < 1e-12 && sp.out_per_turn === sb.out_per_turn, 'the base\'s seconds a token / the ratio, at the base\'s turn size');
  // tooth: a base with no loaded speed of its own leaves the scaled entry with no speed
  const d = clone(data); d.task.entries.find(x => x.id === e.speed.base).speed = null;
  assert.strictEqual(FM.taskSpeed(d, FM.taskEntry(d, e.id)).status, data.task.settings.unknown_label);
});

test('a streamed loaded speed reproduces its own run: prefill + decode at the run\'s own tokens = lanes x output / tok/s', () => {
  data.task.entries.filter(e => e.speed && e.speed.kind === 'loaded' && e.speed.streamed.v).forEach(e => {
    const sp = FM.taskSpeed(data, e), x = e.speed, fresh = x.prompt_per_turn.v * (1 - x.cached_share.v);
    const turn = fresh / sp.lane_prefill_tps + x.out_per_turn.v * sp.s_per_token;
    assert(Math.abs(turn / (e.lanes * x.out_per_turn.v / x.tok_s.v) - 1) < 1e-9, e.id);
  });
});

test('a loaded rate prices only a sample near its own turn size: the B70 rows (106-131 tokens a turn) are UNKNOWN on the omp A/B (409)', () => {
  const lim = data.task.settings.max_turn_tokens_ratio.v, s = sample(data, OMP);
  ['odie-b70-qwen4-xeserve-24', 'odie-b70-qwen4-xeserve-6', 'odie-b70-qwen4-bline-16', 'odie-b70-qwen4-bline-6'].forEach(id => {
    const r = row(s, id); assert.strictEqual(r.status, data.task.settings.unknown_label, id); assert(/tokens a turn/.test(r.why), r.why);
  });
  assert.deepStrictEqual(s.ranked.map(r => r.entry), ['snoopy-qwen4svc', 'snoopy-qwen4svc-strata-main', 'snoopy-qwen4svc-omp-v3'], 'the A/B ranks its own two arms, behind the live qwen4svc (its base\'s loop speed x the switch\'s ABBA ratio)');
  // the B70 rows are inside the ratio on the pool sample and stay ranked; the snoopy loop rate (409 tokens a turn) and the entry
  // scaled from it are not, on the pool's 115
  const p = sample(data, POOL);
  data.task.entries.filter(e => e.speed && e.speed.kind === 'loaded').forEach(e => {
    const r = row(p, e.id), x = e.speed.out_per_turn.v, inside = Math.max(r.out_per_turn ? r.out_per_turn / x : 0, r.out_per_turn ? x / r.out_per_turn : 0) <= lim;
    if (/^odie-b70/.test(e.id)) { assert.strictEqual(r.status, 'OK', e.id + ': ' + r.why); assert(inside); }
  });
  ['snoopy-qwen4svc-strata-main', 'snoopy-qwen4svc'].forEach(id => { const r = row(p, id); assert.strictEqual(r.status, data.task.settings.unknown_label, id); assert(/tokens a turn/.test(r.why), r.why); });
  // tooth: with no ratio set the stretched rows come back
  const d = clone(data); d.task.settings.max_turn_tokens_ratio = null;
  assert(row(sample(d, OMP), 'odie-b70-qwen4-bline-6').status === 'OK');
});

test('a streamed entry needs the sample\'s prompt tokens: missing, it is UNKNOWN with why, never priced without prefill', () => {
  const d = clone(data); d.task.settings.max_turn_tokens_ratio = null;   // the turn-size guard would refuse it first
  d.task.workloads[W].samples[OMP].subjects.qwen4_35b.prompt_per_turn = null;
  const r = row(sample(d, OMP), 'odie-b70-qwen4-vllm-24');
  assert.strictEqual(r.status, data.task.settings.unknown_label); assert(/prefill/.test(r.why));
});

test('planted: the faster-tok/s variant loses on time per passing task (more turns, longer tool waits, fewer passes), and wins once those match', () => {
  const d = clone(data), smp = d.task.workloads[W].samples[OMP], base = d.task.entries.find(e => e.id === 'snoopy-qwen4svc-strata-main');
  // a variant with its own speed 1.3x the base's, but 1.4x the turns, 1.5x the tool wait and a 0.6 pass rate
  d.task.entries.push({ id: 'planted-fast', label: 'planted: faster tok/s, worse loop', subject: 'planted_fast', variant: null, lanes: base.lanes,
    speed: Object.assign(clone(base.speed), { tok_s: Object.assign(clone(base.speed.tok_s), { v: 1.3 * base.speed.tok_s.v }) }) });
  const q = smp.subjects.qwen4_35b, mk = (x, f) => Object.assign(clone(x), { v: f(x.v) });
  smp.subjects.planted_fast = Object.assign(clone(q), { turns_per_task: mk(q.turns_per_task, x => 1.4 * x), tool_s_per_turn: mk(q.tool_s_per_turn, x => 1.5 * x), pass_rate: mk(q.pass_rate, () => 0.6) });
  let s = sample(d, OMP), f = row(s, 'planted-fast'), b = row(s, base.id);
  assert.strictEqual(f.status, 'OK', f.why);
  assert(f.speed.tok_s > b.speed.tok_s && f.rank_by_tok_s < b.rank_by_tok_s, 'by tok/s alone the planted variant ranks first');
  assert(f.rank > b.rank && f.card_s_per_pass > b.card_s_per_pass, 'by time per passing task it ranks below its base: ' + f.card_s_per_pass + ' vs ' + b.card_s_per_pass);
  assert(f.lane_s_per_pass > f.task_s, 'a pass rate below 1 costs');
  // tooth: give it the base's loop and its faster tok/s wins
  Object.assign(smp.subjects.planted_fast, { turns_per_task: clone(q.turns_per_task), tool_s_per_turn: clone(q.tool_s_per_turn), pass_rate: clone(q.pass_rate) });
  s = sample(d, OMP); assert(row(s, 'planted-fast').rank < row(s, base.id).rank);
});

test('the omp A/B: lane-seconds a valid draft as predicted from turns, tokens, tool wait and pass rate sit inside the record\'s bands (checks are data)', () => {
  const s = sample(data, OMP);
  assert.strictEqual(s.rank_by, 'card-seconds a passing task'); assert.deepStrictEqual(s.unmodelled, []);
  assert.strictEqual(s.checks.length, P[OMP].checks.length); assert(s.checks.length >= 2);
  s.checks.forEach(c => assert.strictEqual(c.status, 'IN', c.entry + ' ' + c.metric + ' predicted ' + c.predicted + ' outside [' + c.band + ']'));
  const b = row(s, 'snoopy-qwen4svc-strata-main'), o = row(s, 'snoopy-qwen4svc-omp-v3');
  assert(o.lane_s_per_pass / b.lane_s_per_pass > 1.2, 'the LoRA costs more lane time a valid draft, as measured (1.35x)');
  assert(b.tool_s_per_turn > 0 && b.pass_rate < 1);
  // tooth: without the tool wait the base's prediction falls out of its band
  const d = clone(data); Object.values(d.task.workloads[W].samples[OMP].subjects).forEach(x => { x.tool_s_per_turn = null; });
  const s2 = sample(d, OMP);
  assert(s2.unmodelled.some(u => /tool wait/.test(u)));
  assert.strictEqual(s2.checks.find(c => c.entry === b.entry).status, 'OUT');
});

test('a term one rankable row lacks is left out for every row and named: no pass rate for one subject ranks the whole sample per attempt', () => {
  const d = clone(data); d.task.workloads[W].samples[OMP].subjects['qwen4-35b-omp-v3-lora'].pass_rate = null;
  const s = sample(d, OMP);
  assert.strictEqual(s.terms.pass, false); assert(/attempt/.test(s.rank_by)); assert(s.unmodelled.some(u => /pass rate/.test(u)));
  s.ranked.forEach(r => { assert.strictEqual(r.pass_rate, null); assert.strictEqual(r.rank_s, r.card_s); });
  assert(sample(data, POOL).ranked.every(r => r.pass_rate === null), 'the pool sample has no pass rate: ranked per attempt');
});

test('an edited entry carries its registry variant\'s edit spec: adapter, rank, alpha, targets, layers, merged or runtime, quant', () => {
  const r = row(sample(data, OMP), 'snoopy-qwen4svc-omp-v3'), sp = r.edit.spec;
  assert.strictEqual(r.edit.kind, 'lora'); assert.strictEqual(r.edit.variant, 'qwen4-35b-omp-v3-lora');
  ['adapter', 'rank', 'alpha', 'targets', 'layers', 'apply', 'quant'].forEach(k => assert(k in sp, k));
  assert.strictEqual(sp.apply, 'merged'); assert.strictEqual(sp.rank, 16); assert.strictEqual(sp.alpha, 32);
  assert(!('what' in FM.taskEntry(data, r.entry).edit), 'the spec lives in the registry, not copied onto the entry');
});

test('an unknown workload or sample is refused, naming what exists', () => {
  assert.strictEqual(FM.taskRank(data, 'nope').status, 'UNMODELLED');
  assert(/omp-ab-1209/.test(FM.taskRank(data, W, 'nope').why));
});

console.log(passed + ' passed');
