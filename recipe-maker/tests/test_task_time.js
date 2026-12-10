'use strict';
// Time per task (src/model.js taskSpeed / taskTime / taskRank, data/task-profiles.json, node report.js --task): Recipe Maker ranks
// serving entries by card-seconds a task, not tok/s. Run after python3 build.py (it reads data.json, where build.py has read each
// ledger speed from its run row).
const assert = require('assert'), fs = require('fs'), path = require('path');
const FM = require('../src/model.js');
const data = JSON.parse(fs.readFileSync('data.json', 'utf8'));
const clone = x => JSON.parse(JSON.stringify(x));
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok ' + name); };
const W = 'gen5-pool-draft', POOL = 'pool-1209', OMP = 'omp-ab-1209';
const sample = (d, s) => FM.taskRank(d, W, s).samples[0];
const row = (smp, id) => smp.ranked.find(r => r.entry === id) || smp.unknown.find(r => r.entry === id);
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

test('the rank changes when the measured turns are entered: UNKNOWN and unranked without them, below base with them', () => {
  const d = clone(data), subj = 'qwen4-35b-omp-v3-lora', saved = d.task.workloads[W].samples[OMP].subjects[subj];
  delete d.task.workloads[W].samples[OMP].subjects[subj];
  let s = sample(d, OMP), omp = row(s, 'snoopy-qwen4svc-omp-v3');
  assert.strictEqual(omp.status, data.task.settings.unknown_label);
  assert(/turns/.test(omp.why) && !s.ranked.some(r => r.entry === omp.entry));
  assert.strictEqual(omp.speed.status, 'OK', 'its speed is still known (inherited)');
  assert(s.ranked.some(r => r.entry === 'snoopy-qwen4svc-strata-main'));
  d.task.workloads[W].samples[OMP].subjects[subj] = saved;
  s = sample(d, OMP);
  assert(row(s, 'snoopy-qwen4svc-omp-v3').rank > row(s, 'snoopy-qwen4svc-strata-main').rank);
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

test('a ledger speed is the run row\'s own field, read at build time', () => {
  const e = data.task.entries.find(x => x.speed && x.speed.kind === 'ledger');
  const files = fs.readdirSync('runs').filter(f => /^runs(\.\d+)?\.jsonl$/.test(f)).map(f => path.join('runs', f));
  const line = files.map(f => fs.readFileSync(f, 'utf8').split('\n').find(l => l.includes('"id":"' + e.speed.run + '"'))).find(Boolean);
  assert(line, 'run row ' + e.speed.run);
  const m = JSON.parse(line).measured, [h, k] = e.speed.field.split('.');
  assert.strictEqual(e.speed.tok_s.v, m[h][k]); assert.strictEqual(e.speed.tok_s.tag, 'MEASURED');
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
  assert.deepStrictEqual(s.ranked.map(r => r.entry), ['snoopy-qwen4svc', 'snoopy-qwen4svc-strata-main', 'snoopy-qwen4svc-omp-v3'], 'the A/B ranks its own two arms, behind the live qwen4svc (a ledger rate prices any turn size)');
  // every pool row is inside the ratio and stays ranked
  const p = sample(data, POOL);
  data.task.entries.filter(e => e.speed && e.speed.kind === 'loaded').forEach(e => {
    const r = row(p, e.id), x = e.speed.out_per_turn.v; assert.strictEqual(r.status, 'OK', e.id + ': ' + r.why);
    assert(Math.max(r.out_per_turn / x, x / r.out_per_turn) <= lim);
  });
  // tooth: with no ratio set the stretched rows come back
  const d = clone(data); d.task.settings.max_turn_tokens_ratio = null;
  assert(row(sample(d, OMP), 'odie-b70-qwen4-bline-6').status === 'OK');
});

test('a streamed entry needs the sample\'s prompt tokens: missing, it is UNKNOWN with why, never priced without prefill', () => {
  const d = clone(data); d.task.settings.max_turn_tokens_ratio = null;   // the turn-size guard would refuse it first
  const r = row(sample(d, OMP), 'odie-b70-qwen4-vllm-24');
  assert.strictEqual(r.status, data.task.settings.unknown_label); assert(/prefill/.test(r.why));
});

test('an unknown workload or sample is refused, naming what exists', () => {
  assert.strictEqual(FM.taskRank(data, 'nope').status, 'UNMODELLED');
  assert(/omp-ab-1209/.test(FM.taskRank(data, W, 'nope').why));
});

console.log(passed + ' passed');
