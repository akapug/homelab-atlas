'use strict';
// Variants registry priced by Recipe Maker (src/model.js variantReport, data/variants.json): a variant of the multibox model gets a
// PREDICTED speed per layout from the same pipelinePlan / pipelineRoof as the multibox candidates; an untried prune is priced from its
// base; a family the multibox model does not hold is NOT PRICED; quality is never predicted, only measured or UNMEASURED.
const assert = require('assert'), fs = require('fs');
const FM = require('../src/model.js');
const data = JSON.parse(fs.readFileSync('data.json', 'utf8'));
FM.applyCal(data);
const clone = x => JSON.parse(JSON.stringify(x));
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok ' + name); };
const rep = d => FM.variantReport(d || data), row = (R, fam, id) => R.families.find(f => f.family === fam).rows.find(r => r.id === id);
const at = (r, layout) => r.predicted.find(p => p.layout === layout);

test('a registry variant with a multibox store prices as that multibox candidate does (same plan, same roof)', () => {
  const R = rep(), p = at(row(R, 'qfn', 'qfn-ud-q4kxl'), 'cards-3');
  const cand = data.multibox.candidates.find(c => c.id === 'qfn-udq4kxl-3card'), plan = FM.pipelinePlan(data, cand);
  assert.strictEqual(plan.status, 'OK'); assert.strictEqual(p.status, 'PREDICTED'); assert.strictEqual(p.tag, 'PREDICTED');
  assert(Math.abs(p.tok_s - FM.pipelineRoof(data, plan, 1).per_stream_tps) < 1e-9, p.tok_s);
  assert(Math.abs(p.weights_gb - plan.weights_gb) < 1e-6);
});

test('an untried prune is priced from its base: fewer bytes, the same experts read a token, and it fits where the base does not', () => {
  const R = rep(), base = row(R, 'qfn', 'qfn-ud-q6kxl'), w = row(R, 'qfn', 'qfn-ud-q6kxl@reap50');
  assert(w.whatif && w.total_bytes < 0.75 * base.total_bytes, 'a half-pruned Q6 is far smaller');
  assert.strictEqual(at(base, 'cards-3').status, 'DOES NOT FIT');
  assert.strictEqual(at(w, 'cards-3').status, 'PREDICTED');
  // pruning shrinks the weights, not the experts one token reads: a layout both fit prices alike
  const b4 = row(R, 'qfn', 'qfn-ud-q4kxl'), w4 = row(R, 'qfn', 'qfn-ud-q4kxl@reap50');
  assert(at(w4, 'cards-3').weights_gb < at(b4, 'cards-3').weights_gb);
  assert(Math.abs(at(w4, 'cards-3').tok_s / at(b4, 'cards-3').tok_s - 1) < 0.1, 'decode reads k experts either way');
});

test('a real prune file is priced from its own bytes and its experts kept', () => {
  const R = rep(), r = row(R, 'qfn', 'qfn-reap288-q4km'), p = r.predicted.find(x => x.status === 'PREDICTED');
  assert(p, 'REAP-288 Q4_K_M fits some layout'); assert.strictEqual(p.experts_kept, 288); assert.strictEqual(p.parent, 'qfn-ud-q4kxl');
});

test('quality is never predicted: what-if rows read UNMEASURED, and a variant with no reading is UNMEASURED, not a neighbour\'s number', () => {
  const R = rep();
  for (const f of R.families) for (const r of f.rows) {
    const reg = (data.variants.families.find(x => x.id === f.family).variants.find(v => v.id === r.id)) || null;
    for (const k of ['fidelity', 'screen', 'speed']) assert.strictEqual(r.readings[k].status, reg && reg[k] ? 'MEASURED' : 'UNMEASURED', r.id + ' ' + k);
  }
  const w = row(R, 'qfn', 'qfn-ud-q4kxl@reap25');
  assert.strictEqual(w.readings.fidelity.status, 'UNMEASURED'); assert.strictEqual(w.readings.speed.status, 'UNMEASURED');
  assert(!JSON.stringify(R).includes('"predicted_quality"'));
  assert(/needs a screen|need a screen|screen/.test(R.quality_line));
});

test('a family the multibox model does not hold is NOT PRICED, with the reason', () => {
  const p = row(rep(), 'glm53', 'glm53-ud-q3kxl').predicted;
  assert(p.length && p.every(x => x.status === 'NOT PRICED' && /no multibox model/.test(x.why)));
});

test('a variant with no byte split is NOT PRICED, never guessed', () => {
  const p = row(rep(), 'qfn', 'qfn-gsq-iq2xs').predicted;
  assert(p.every(x => x.status === 'NOT PRICED' && /price_from/.test(x.why)));
});

test('layouts and what-if prunes are settings: removing them removes the rows', () => {
  const d = clone(data); FM.applyCal(d);
  d.variants.settings.layouts = d.variants.settings.layouts.slice(0, 1); d.variants.settings.whatif_prunes = [0.1];
  const R = rep(d), q = R.families.find(f => f.family === 'qfn');
  assert.strictEqual(row(R, 'qfn', 'qfn-ud-q4kxl').predicted.length, 1);
  assert(q.rows.some(r => r.id === 'qfn-ud-q4kxl@reap10') && !q.rows.some(r => r.id === 'qfn-ud-q4kxl@reap50'));
  d.variants.settings.whatif_bases = [];
  assert(!rep(d).families.find(f => f.family === 'qfn').rows.some(r => r.whatif));
});

test('a layout naming a candidate the multibox data lacks is refused with that name', () => {
  const d = clone(data); FM.applyCal(d);
  d.variants.settings.layouts = [{ id: 'x', label: 'x', candidate: 'no-such-candidate' }];
  const p = row(rep(d), 'qfn', 'qfn-ud-q4kxl').predicted[0];
  assert.strictEqual(p.status, 'NOT PRICED'); assert(/no-such-candidate/.test(p.why));
});

test('a layout whose hop has no measured round trip is NOT PRICED, never DOES NOT FIT (the public copy holds no hop times)', () => {
  const d = JSON.parse(JSON.stringify(data)); d.network.hop_rtt = [];
  const p = at(row(rep(d), 'qfn', 'qfn-ud-q4kxl'), 'cards-3');
  assert.strictEqual(p.status, 'NOT PRICED', p.why); assert(/no measured round trip/.test(p.why));
});

console.log(passed + ' tests passed');
