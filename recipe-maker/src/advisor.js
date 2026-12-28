#!/usr/bin/env node
// Planner advice built on src/model.js: the layer map's calibration summary, the route-trim proposer (the layer map plans a
// late-layer trim on a measured recipe) and the upgrade advisor (which lane binds each box's best quality-passing recipe, and
// which catalog part would buy >= suggest_min_gain of decode). report.js prints these; build.py stores them in data.json
// (node src/advisor.js --json prints {layer_maps, trim, upgrades}).
'use strict';
(function () {
  const fs = require('fs'), path = require('path');
  const FM = require('./model.js'), ACC = require('./accuracy.js');
  const v = FM.v;

  function ledger(file) {
    return require('./ledger.js').rows(file);
  }
  // the KL / top-1 gate a run stands on (as the box map reads it): its own measured gate, else the newest gate measured on the
  // same store (model, engine and recipe.store equal) with the same arithmetic, else today's planner quality check on its recipe.
  // The arithmetic (PR 1 of the Atlas): route trim, runtime repack, and the build, patches, expert chunking, KV type, quant and attention mode
  // where both runs declare one. A field only one side declares cannot refuse; the basis names it
  function arithmetic(run) {
    const r = run.recipe || {}, c = r.conditions || {}, sv = r.serving || {}, s = x => (x === undefined || x === null ? null : JSON.stringify(x));
    return { trim: s(r.trim || []), rtr: s(!!r.rtr), commit: s(run.commit || run.engine_commit || r.commit || r.engine_commit || c.commit || c.engine_commit),
      build: s(run.build || r.engine_build || r.engine_pkg || c.package || (run.measured || {}).build), patches: s(run.patches || r.patches || c.patches),
      chunking: s(r.expert_chunking || (c.levers || {}).expert_chunking),
      kv_type: s(r.kv_type || sv.kv || c.kv_type || c.kv), quant: s(r.quant || r.quant_mode || c.quant_mode), attention: s(r.attn_mode || c.attn_mode) };
  }
  function ownGate(m) {
    const g = m.kl_gate || {}, x = String(m.kl_verdict || g.verdict || '');
    return x ? { status: x.startsWith('PASS') ? 'PASS' : x.startsWith('FAIL') ? 'FAIL' : 'UNKNOWN', kl: m.kl !== undefined ? m.kl : g.kl_mean, top1: m.top1 !== undefined ? m.top1 : g.top1 } : null;
  }
  function runQuality(data, run, runs) {
    const own = ownGate(run.measured || {});
    if (own) return Object.assign({ basis: "this run's KL / top-1 gate (" + run.id + ')' }, own);
    const mine = arithmetic(run), differs = (a, b) => Object.keys(a).some(k => a[k] !== null && b[k] !== null && a[k] !== b[k]);
    const same = runs.filter(x => x.id !== run.id && x.model === run.model && x.engine === run.engine && ownGate(x.measured || {}) &&
      JSON.stringify((x.recipe || {}).store) === JSON.stringify((run.recipe || {}).store) && !differs(mine, arithmetic(x))).sort((a, b) => String(b.when).localeCompare(String(a.when)))[0];
    if (same) {
      const theirs = arithmetic(same), open = Object.keys(mine).filter(k => (mine[k] === null) !== (theirs[k] === null));
      return Object.assign({ basis: 'KL / top-1 gate of the same store (' + same.id + (open.length ? '; declared by one run only: ' + open.join(', ') : '') + ')' }, ownGate(same.measured));
    }
    const c = FM.checkRecipe(data, run.recipe, null, { predict: false }).checks.find(x => x.id === 'quality');
    return { status: c ? c.status : 'UNKNOWN', kl: null, top1: null, basis: 'planner quality check: ' + (c ? c.detail : 'none') };
  }
  // per box and model: the fastest measured run that went fine and carries no confounded caveat, is predicted by the planner and passes quality
  function bestPassing(data, runs) {
    const skip = new Set(data.upgrade.settings.exclude_tags), out = {}, why = [];
    runs.forEach(run => {
      const r = run.recipe || {};
      if (r.kind === 'dllm' || (run.tags || []).some(t => skip.has(t)) || ACC.wentBad(run).length || require('./ledger.js').caveated(run).length) return;
      const ph = ACC.primaryPhase(run), meas = ph && ((run.measured || {}).decode_tps || {})[ph];
      if (!(meas > 0)) return;
      const k = run.box + '|' + run.model;
      if (out[k] && out[k].measured >= meas) return;
      const q = runQuality(data, run, runs);
      if (q.status !== 'PASS') { why.push({ run: run.id, why: 'quality ' + q.status + ' (' + q.basis + ')' }); return; }
      const p = FM.predictRecipe(data, r);
      if (p.status !== 'PREDICTED' || !(p.decode_tps > 0)) { why.push({ run: run.id, why: p.status !== 'PREDICTED' ? 'UNMODELLED: ' + p.why : 'draft speed UNMODELLED: ' + p.draft_why }); return; }
      out[k] = { run, recipe: r, phase: ph, measured: meas, quality: q, pred: p };
    });
    return { best: Object.values(out), skipped: why };
  }

  // ---------- layer map ----------
  function mapSummary(data) {
    return Object.keys((data.layer_maps || {}).models || {}).map(mk => {
      const lm = FM.layerMap(data, mk), M = data.layer_maps.models[mk];
      return { model: mk, status: lm.status, why: lm.why, unit: M.unit, dof: lm.dof, alpha: lm.alpha, residual_max: lm.residual_max || null,
        // derived copies name their catalog tag as provenance (data.json counts each tagged catalog value once)
        bands: M.bands.map((b, i) => ({ layers: b.layers, provenance: b.tag, value: b.fit ? (lm.beta || []).find(x => x.layers === b.layers) || null : b.kl, fit: !!b.fit, src: b.src, url: b.url || null })),
        unknown_layers: lm.layer_ids.filter((_, l) => lm.band[l] < 0),
        line: lm.line ? { base_kl: lm.line.base_kl, slope_kl: lm.line.slope_kl, base_top1: lm.line.base_top1, slope_top1: lm.line.slope_top1, max_eff: lm.line.max_eff, binds: lm.line.binds } : null,
        points: lm.points, claims: (lm.claims || []).map(({ tag, ...c }) => Object.assign(c, { provenance: tag })), weights: lm.w || null, layer_ids: lm.layer_ids };
    });
  }
  // the 2-bit damage of a recipe weighted by the map (0 when nothing is 2-bit), or null
  function recipeEff(data, r) {
    const w = FM.layerWeights(data, r.model), dm = w && FM.recipeDamage(data, r);
    return dm && dm.d ? dm.d.reduce((a, x, l) => a + x * w[l], 0) / dm.d.length : null;
  }
  // contiguous planner layers with the same keep -> trim bands in model layer ids
  function keepBands(m, keep) {
    const ids = m.layer_ids || Array.from({ length: m.L }, (_, l) => l), out = [];
    for (let l = 0; l < m.L; l++) {
      if (keep[l] >= m.k) continue;
      const last = out[out.length - 1];
      if (last && last.keep === keep[l] && last.layers[1] === ids[l - 1] && l > 0 && keep[l - 1] === keep[l]) last.layers[1] = ids[l];
      else out.push({ layers: [ids[l], ids[l]], keep: keep[l] });
    }
    return out;
  }
  // Route-trim proposer: from a measured recipe, trim the least sensitive layers first (one rank at a time, down to
  // layer_maps.settings.trim_min_keep) while the map's predicted KL stays under the bar by the map's largest KL residual and
  // its predicted top-1 over the bar by its largest top-1 residual (settings.plan_margin = max_residual)
  function proposeTrim(data, best) {
    const r = best.recipe, mk = r.model, m = data.models[mk], lm = FM.layerMap(data, mk), M = ((data.layer_maps || {}).models || {})[mk];
    const head = { box: r.box, model: mk, engine: r.engine, base_run: best.run.id, base_measured: best.measured };
    if (!M || !M.trim) return Object.assign(head, { status: 'UNKNOWN', why: 'no trim unit in the layer map of ' + mk });
    if (!lm || lm.status !== 'calibrated') return Object.assign(head, { status: 'UNKNOWN', why: 'layer map ' + (lm ? lm.why : 'missing') });
    const ts = FM.trimSupport(data, r);
    if (ts.status === 'no') return Object.assign(head, { status: 'none', why: ts.src });
    const S = data.layer_maps.settings, Q = data.checks.quality;
    if (v(S.plan_margin) !== 'max_residual') return Object.assign(head, { status: 'UNKNOWN', why: 'plan_margin rule ' + v(S.plan_margin) + ' is not known' });
    const base = FM.predictRecipe(data, Object.assign({}, r, { trim: [] }));
    if (base.status !== 'PREDICTED') return Object.assign(head, { status: 'UNKNOWN', why: base.why });
    const miss = base.trim.miss_by_layer, eff = recipeEff(data, r) || 0, mg = lm.residual_max;
    const budget = { kl: Q.bar_kl - mg.kl, top1: Q.bar_top1 + mg.top1 };
    const keep = new Int16Array(m.L).fill(m.k), minKeep = v(S.trim_min_keep);
    const ok = () => { const t = FM.trimKl(data, mk, keep, miss); const q = t.kl === null ? null : FM.mapQuality(data, mk, eff, t.kl); return q && q.kl <= budget.kl && q.top1 >= budget.top1 ? q : null; };
    // least sensitive first (map value per layer), later layers first on a tie
    const order = lm.layer_ids.map((id, l) => l).filter(l => lm.s[l] !== null).sort((a, b) => lm.s[a] - lm.s[b] || b - a);
    order.forEach(l => { while (keep[l] > minKeep) { keep[l]--; if (!ok()) { keep[l]++; break; } } });
    const bands = keepBands(m, keep);
    if (!bands.length) return Object.assign(head, { status: 'none', why: 'no trim step fits the budget (KL <= ' + budget.kl.toFixed(4) + ', top-1 >= ' + budget.top1.toFixed(3) + ')' });
    const rec = Object.assign({}, r, { id: (r.id || best.run.id) + '-trim', label: 'PROPOSED by the layer map: ' + (r.label || r.id) + ' + route trim ' + bands.map(b => 'keep ' + b.keep + ' on ' + b.layers.join('-')).join(', ') + ' (picks that miss VRAM)', trim: bands, proposed_by: 'lab-notes-13f0 src/advisor.js proposeTrim (layer map)' });
    const p = FM.predictRecipe(data, rec), t = FM.trimKl(data, mk, keep, miss), q = FM.mapQuality(data, mk, eff, t.kl);
    // scale from the measured run's own prediction: a base run that already trims must not count its trim twice
    const own = r.trim && r.trim.length ? FM.predictRecipe(data, r) : base;
    const ck = FM.checkRecipe(data, rec, null, { predict: false }).checks.find(c => c.id === 'quality');
    return Object.assign(head, { status: 'proposed', engine_support: ts, trim: bands, recipe: rec, budget, margin: mg,
      predicted: { label: 'PREDICTED (layer map; trim KL from CLAIMED + INFERRED map values)', decode_planner_before: base.decode_tps, decode_planner: p.decode_tps,
        decode_scaled: best.measured * p.decode_tps / own.decode_tps, gain: p.decode_tps / base.decode_tps - 1, kl: q.kl, top1: q.top1, trim_kl: t.kl, reads_dropped: p.trim.reads_dropped },
      quality_check: ck && { status: ck.status, detail: ck.detail } });
  }

  // ---------- upgrade advisor ----------
  const LANES = ['vram_bw', 'vram_cap', 'dram_bw', 'dram_cap', 'pmem_bw', 'pmem_cap', 'nvme_bw', 'cpu'];
  // a CPU-side tier reads at min(read ceiling, CPU kernel rate): where the two sit together neither alone moves decode, so the
  // pair is probed too and binds as one lane when its gain beats its members' gains compounded by settings.co_binding_min_extra
  // (lanes on different tiers just add up; lanes that sit together gain far more as a pair)
  const COMBOS = [['dram_bw', 'cpu'], ['pmem_bw', 'cpu']];
  const tierGiB = (p, id) => (p.tiers || []).filter(t => t.id === id || (id === 'gpu' && /^gpu/.test(t.id))).reduce((a, t) => a + t.experts_gib, 0);
  const merge = (r, knobs, lane) => {
    const kn = Object.assign({}, r.knobs || {}, knobs || {}), L0 = kn.lane || {}, L = lane || {};
    kn.lane = { scale: Object.assign({}, L0.scale, L.scale), add_gib: Object.assign({}, L0.add_gib) };
    Object.entries(L.add_gib || {}).forEach(([k, x]) => kn.lane.add_gib[k] = (kn.lane.add_gib[k] || 0) + x);
    return Object.assign({}, r, { knobs: kn });
  };
  // one lane made p x faster or bigger, nothing else; null when the box has no such lane
  function probe(data, r, base, lane, p) {
    const box = data.boxes[r.box];
    if (/^pmem/.test(lane) && !box.pmem) return null;
    if (lane.indexOf('+') > 0) return merge(r, null, { scale: Object.fromEntries(lane.split('+').map(x => [x, p])) });
    if (/_bw$|^cpu$/.test(lane)) return merge(r, null, { scale: { [lane]: p } });
    if (lane === 'vram_cap') {
      if (r.banks_experts || r.banks_gib) return Object.assign({}, r, r.banks_experts ? { banks_experts: Math.round(r.banks_experts * p) } : {}, r.banks_gib ? { banks_gib: r.banks_gib * p } : {});
      return merge(r, null, { add_gib: { vram: (p - 1) * tierGiB(base, 'gpu') } });
    }
    if (lane === 'dram_cap') return merge(r, null, { add_gib: { dram: (p - 1) * (tierGiB(base, 'dram') || v(box.dram.usable_gib)) } });
    if (lane === 'pmem_cap') return merge(r, null, { add_gib: { pmem: (p - 1) * v(box.pmem.gib) } });
    return null;
  }
  const priceOf = part => part.price_usd ? v(part.price_usd) : part.price_each_usd ? v(part.price_each_usd).map(x => x * (part.qty || 1)) : null;
  function partEffect(data, b, part, min) {
    const r = b.recipe, br = part.bracket;
    const arms = br ? [br.lo, br.hi] : [null];
    const preds = arms.map(x => FM.predictRecipe(data, merge(r, Object.assign({}, part.knobs || {}, br && x !== null && x !== undefined ? { [br.knob]: x } : {}), part.lane)));
    const bad = preds.find(p => p.status !== 'PREDICTED');
    if (bad) return { id: part.id, part: part.part, status: 'UNMODELLED', why: bad.why };
    const after = preds.map(p => p.decode_tps), gain = after.map(x => x / b.pred.decode_tps - 1);
    const scaled = after.map(x => b.measured * x / b.pred.decode_tps), d = scaled.map(x => x - b.measured), price = priceOf(part);
    const lo = Math.min.apply(null, gain), hi = Math.max.apply(null, gain);
    const why = [];
    if (lo < min) why.push('gain ' + (100 * lo).toFixed(1) + ' % < suggest_min_gain ' + (100 * min).toFixed(0) + ' %');
    if (!b.binding.split('+').every(l => part.lanes.indexOf(l) >= 0)) why.push('lane ' + part.lanes.join('/') + ' is not the binding lane (' + b.binding + ')');
    if (b.quality.status !== 'PASS') why.push('quality ' + b.quality.status);
    return { id: part.id, part: part.part, lanes: part.lanes, status: 'PREDICTED', suggested: !why.length, why_not: why,
      gain: [lo, hi], tok_s: { planner_before: b.pred.decode_tps, planner_after: [Math.min.apply(null, after), Math.max.apply(null, after)], measured_before: b.measured, scaled_after: [Math.min.apply(null, scaled), Math.max.apply(null, scaled)] },
      price_usd: price, price_date: part.price_date || null, price_src: (part.price_usd || part.price_each_usd || {}).src || null,
      usd_per_tok_s: price && Math.max.apply(null, d) > 0 ? [price[0] / Math.max.apply(null, d), Math.min.apply(null, d) > 0 ? price[1] / Math.min.apply(null, d) : null] : null,
      bracket: br ? br.src : null, caveat: part.caveat || null };
  }
  function upgradeAdvice(data, runs, passing) {
    const U = data.upgrade, S = U.settings, min = S.suggest_min_gain, P = S.probe_scale;
    const B = passing || bestPassing(data, runs), boxes = {};
    Object.keys(data.boxes).forEach(bk => boxes[bk] = { box: bk, models: [], suggestions: [], unpriced: [] });
    B.best.forEach(b => {
      const r = b.recipe, one = l => {
        const x = probe(data, r, b.pred, l, P), p = x && FM.predictRecipe(data, x);
        return p && p.status === 'PREDICTED' ? { lane: l, gain: p.decode_tps / b.pred.decode_tps - 1 } : null;
      };
      const single = LANES.map(one).filter(Boolean);
      const pairs = COMBOS.filter(c => c.every(l => single.some(x => x.lane === l))).map(c => one(c.join('+')))
        .filter(x => x && (1 + x.gain) / x.lane.split('+').reduce((a, l) => a * (1 + single.find(y => y.lane === l).gain), 1) - 1 > S.co_binding_min_extra);
      const lanes = single.concat(pairs).sort((x, y) => y.gain - x.gain);
      b.binding = lanes.length && lanes[0].gain > 1e-3 ? lanes[0].lane : 'none';
      const parts = U.parts.filter(x => x.box === r.box).map(x => partEffect(data, b, x, min));
      const row = { model: r.model, engine: r.engine, run: b.run.id, recipe: r.id || null, phase: b.phase, measured_tok_s: b.measured, predicted_tok_s: b.pred.decode_tps,
        quality: b.quality, ms_per_lane: b.pred.ms_per_lane, probe_scale: P, lanes, binding: b.binding, parts };
      boxes[r.box].models.push(row);
      parts.filter(x => x.suggested).forEach(x => boxes[r.box].suggestions.push(Object.assign({ box: r.box, model: r.model, run: b.run.id }, x)));
      const top = lanes[0];
      if (top && top.gain >= min && !U.parts.some(x => x.box === r.box && top.lane.split('+').every(l => x.lanes.indexOf(l) >= 0)))
        boxes[r.box].unpriced.push({ box: r.box, model: r.model, run: b.run.id, lane: top.lane, probe_gain: top.gain, why: 'the binding lane gains >= ' + (100 * min).toFixed(0) + ' % at ' + P + 'x, but no catalog part (data/upgrades.json parts) prices it' });
    });
    const all = [].concat.apply([], Object.values(boxes).map(x => x.suggestions));
    return { settings: S, built: data.meta.built, boxes, suggestions: all, skipped: B.skipped };
  }
  function trimProposals(data, runs, passing) {
    return (passing || bestPassing(data, runs)).best.map(b => proposeTrim(data, b)).filter(x => x.status !== 'none');
  }
  // The all-in-VRAM frontier, MEASURED on odie's two B70s (window 4, 2026-11-18): the largest context that keeps every
  // cell in VRAM at each slot count. A recipe above it for its slot count spills; one below it leaves capacity unused.
  // Source: lab notes. Kept in step with
  // tools/placement_proof.py FRONTIER, which refuses a recipe that breaks it - this proposes the point, that enforces it.
  const FRONTIER = { odie: { 8: 131072, 16: 131072, 24: 90112, 32: 65536, 48: 36864 } };
  // Idle VRAM a card may be left with at the frontier before it counts as a loss. Card 2's own expert-cache reserve is
  // 2,048 MiB and no measured point reaches zero (card 1 leaves 3.6-4.3 GiB, card 2 1.8), so the bar is that reserve.
  const IDLE_VRAM_BAR_GIB = 2.0;

  // capacity-first sizing: propose the frontier point for a box + model + slot count, and name the idle bytes left with the engine
  // cut that would use them. The pre-flight refuses a bad recipe; this is the other half - it says what to run.
  function proposeFrontier(data, best) {
    const r = best.recipe, mk = r.model, box = r.box;
    const head = { box: box, model: mk, engine: r.engine, base_run: best.run.id, base_measured: best.measured };
    const table = FRONTIER[box];
    if (!table) return Object.assign(head, { status: 'UNKNOWN', why: 'no measured frontier for box ' + box });
    const slots = v(r.slots) || v(r.max_slots) || null;
    if (!slots) return Object.assign(head, { status: 'UNKNOWN', why: 'the recipe names no slot count' });
    // the frontier at this slot count: the largest measured count <= slots, else the smallest measured
    const at = Object.keys(table).map(Number).filter(s => s <= slots).sort((a, b) => b - a)[0] || Math.min.apply(null, Object.keys(table).map(Number));
    const limit = table[at];
    const ctx = v(r.context) || v(r.ctx) || null;
    const out = Object.assign(head, { slots: slots, frontier_slots: at, frontier_context: limit });
    if (ctx && ctx > limit) {
      return Object.assign(out, { status: 'ABOVE', why: slots + ' slots x ' + ctx + ' context is above the measured all-in-VRAM frontier (' + at + ' x ' + limit + '): it spills cells it could keep in VRAM', propose: { context: limit } });
    }
    // the idle bytes: what the measured points leave, and the engine cut that would use them
    const idle = { card1_gib: [3.6, 4.3], card2_gib: 1.8 };
    const cut = 'card 1\'s cache stops at its 6,400 pairs (every expert of layers 0-24) and card 2 binds on its 2,048 MiB reserve; using card 1\'s 3.6-4.3 GiB needs sessions placed per card or a layer split above 25';
    if (idle.card1_gib[0] > IDLE_VRAM_BAR_GIB) {
      return Object.assign(out, { status: 'IDLE', idle_gib: idle, why: 'at the frontier the run still leaves ' + idle.card1_gib[0] + '-' + idle.card1_gib[1] + ' GiB idle on card 1 and ' + idle.card2_gib + ' on card 2, above the ' + IDLE_VRAM_BAR_GIB + ' GiB bar', engine_cut: cut });
    }
    return Object.assign(out, { status: 'AT', why: slots + ' slots x ' + (ctx || limit) + ' is at the measured frontier (' + at + ' x ' + limit + ')' });
  }

  function frontierProposals(data, runs, passing) {
    return (passing || bestPassing(data, runs)).best.map(b => proposeFrontier(data, b)).filter(x => x.status !== 'none');
  }

  function all(data, runs) {
    data = FM.fitPass(data);
    const passing = bestPassing(data, runs);   // one sweep for the three lists
    return { layer_maps: mapSummary(data), trim: trimProposals(data, runs, passing), upgrades: upgradeAdvice(data, runs, passing), frontier: frontierProposals(data, runs, passing) };
  }

  const api = { ledger, runQuality, bestPassing, mapSummary, recipeEff, keepBands, proposeTrim, probe, partEffect, upgradeAdvice, trimProposals, proposeFrontier, frontierProposals, all, LANES, FRONTIER, IDLE_VRAM_BAR_GIB };
  module.exports = api;
  if (require.main === module) {
    const ROOT = path.join(__dirname, '..');
    const data = JSON.parse(fs.readFileSync(path.join(ROOT, 'data.json'), 'utf8'));
    FM.applyCal(data);
    const out = all(data, ledger(path.join(ROOT, 'runs', 'runs.jsonl')));
    out.calibration_split = require('./accuracy.js').calibrationSplit(data);
    fs.writeSync(1, JSON.stringify(out, null, process.argv.includes('--json') ? 0 : 1) + '\n');
  }
})();
