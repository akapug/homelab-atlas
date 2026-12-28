#!/usr/bin/env node
// Node report: best projected point at 20 and 25 tok/s per model x box x engine, calibration residuals,
// owner's droopy layout, and a knob-combination search. Usage: node report.js [--json out.json] [--quick]
// One model on one box, solved: node report.js --solve BOX MODEL [--at 20,25]
// Pre-launch check: node report.js --check recipe.json [--json] [--strict] [--models MODELS.json (generic MoE path entries)]. Run ledger accuracy: node report.js --accuracy [runs.jsonl] [--json] [--bucket day|week]
// External validation (community rows, runs/external.jsonl): node report.js --external [--json]
// Dense model with no planner entry (spec from tools/harvest.py): node report.js --dense SPEC.json [--knobs '{"freeDesktop":true}'] [--kv-read-eff X] [--json]
// Dense-path calibration (data/dense-cal.json: fitted terms, predicted vs measured before and after per point): node report.js --dense-cal [--json]
// Screening rounds against the card conditions (runs/screen.jsonl, data/cards): node report.js --screen [--json]
// Batched decode (N concurrent streams, data.batch): node report.js --batch [--json]
// Per-phase roofline + batch landscape (data.roofline): node report.js --roofline [--box B --model M --engine E [--store S] [--tokens T] [--unlock stock|unlocked] [--ctx X] [--draft]] [--json]
// Batch window (bottom-up kernel cost per pipeline stage, data.window; lever table): node report.js --window [CONFIG] [--agents N] [--xfloor K] [--bw GBS] [--stages S] [--anchor ID | --no-anchor] [--source ubench] [--propose LEVER] [--json]
// Agent turns (data.workload.turn_model): node report.js --workload [RUN_ID | all] [--profile NAME] [--trace NAME] [--server NAME] [--n 1,16] [--prefill P] [--decode-one D1] [--fresh F] [--warmup-s S] [--window-s S] [--gap-scale X] [--stagger-scale X] [--json]
// Serving priors (data/priors-serving.json; the ones that apply to a recipe): node report.js --priors [recipe.json] [--json]
// Summit paths per target (data/paths: lineage, composed levers, never-composed pairs): node report.js --paths [--json]
// Layer map + trim proposals + upgrade advisor only (src/advisor.js; also part of the full and --quick reports): node report.js --advice [--json]
'use strict';
const fs = require('fs'), path = require('path');
// Every mode below ends with process.exit(). A pipe write is asynchronous in Node once the pipe is full (64 KiB unread), so an
// exit cut the rest of the report: 12-20, the Atlas checker read `report.js --accuracy` through a pipe and saw 995 of 1,895
// lines on one run in twelve, and refused the README table. Blocking stdout and stderr make every console.log reach the reader
// before the exit, in every mode (tests/test_readme_accuracy.py ReportThroughAPipe).
for (const s of [process.stdout, process.stderr]) if (s._handle && typeof s._handle.setBlocking === 'function') s._handle.setBlocking(true);
const FM = require('./src/model.js');
const ACC = require('./src/accuracy.js');
if (!fs.existsSync(path.join(__dirname, 'data.json'))) { console.error('The data is not worked out yet. Once, half a minute: python3 build.py   Then this again.'); process.exit(2); }
const storedData = fs.readFileSync(path.join(__dirname, 'data.json'), 'utf8'), data = JSON.parse(storedData);
const args = process.argv.slice(2);
const quick = args.includes('--quick');
const t0 = Date.now();
const v = FM.v, GiB = FM.GiB;

// ---------- pre-launch check of one recipe: node report.js --check recipe.json [--json] [--strict] ----------
// exit 0 = no FAIL (UNKNOWN or UNMODELLED allowed unless --strict), 1 = a hard check FAILs (refuse the launch), 2 = bad input, 3 = UNKNOWN or UNMODELLED with --strict
const ci = args.indexOf('--check');
if (ci >= 0) {
  const os = require('os');
  let rs;
  try { rs = JSON.parse(fs.readFileSync(args[ci + 1], 'utf8')); } catch (e) { console.error('cannot read recipe ' + args[ci + 1] + ': ' + e.message); process.exit(2); }
  const list = Array.isArray(rs) ? rs : [rs];
  // Verify once per invocation, before applyCal mutates loaded operands. Ordinary checks need no Python hash process.
  const calibrationFailure = !list.some(r => r.validation) ? null : (() => {
    try {
      const frozen = data.meta.calibration;
      if (!ACC.frozenValid(frozen)) throw new Error('validation: no valid frozen evaluator manifest');
      const crypto = require('crypto');
      for (const [relative, expected] of Object.entries(frozen.evaluator_sha256)) {
        const file = path.resolve(__dirname, relative);
        if (path.relative(__dirname, file).startsWith('..') || path.isAbsolute(relative) || !fs.existsSync(file))
          throw new Error('validation: missing or invalid evaluator ' + relative);
        if (crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex') !== expected)
          throw new Error('validation: stale evaluator ' + relative);
      }
      const hash = require('child_process').execFileSync('python3', ['-I', path.join(__dirname, 'build.py'), '--calibration-data-sha256'],
        { input: storedData, encoding: 'utf8' }).trim();
      if (hash !== frozen.data_sha256) throw new Error('validation: stale effective data');
      return null;
    } catch (e) { return e.message; }
  })();
  // --models FILE: planner model entries of the generic MoE path (tools/harvest.py) join data.models before calibration
  const mi = args.indexOf('--models');
  if (mi >= 0) {
    try { FM.addModels(data, JSON.parse(fs.readFileSync(args[mi + 1], 'utf8'))); } catch (e) { console.error('cannot add models from ' + args[mi + 1] + ': ' + e.message); process.exit(2); }
  }
  FM.applyCal(data);
  let worst = 0;
  const outAll = [], gaps = [];
  for (const r of list) {
    // resolve symlinks only on the box itself (a link elsewhere says nothing about the box's disks)
    const here = os.hostname().split('.')[0] === r.box;
    const resolve = p => { const x = String(p).replace(/^~(?=\/)/, os.homedir()); try { return here ? fs.realpathSync(x) : p; } catch (e) { return p; } };
    const res = FM.checkRecipe(data, r, resolve);
    const pr = res.prediction || null, at = new Date().toISOString();
    const prediction = pr && Object.assign({ basis: 'launch', at, data_built: data.meta.built, calibration: data.meta.calibration || null }, pr);
    if (r.validation) {
      try {
        if (!prediction) throw new Error('validation: no prediction to capture');
        if (calibrationFailure) throw new Error(calibrationFailure);
        prediction.validation = ACC.captureDecision(data, r, candidate => ({ ...(FM.checkRecipe(data, candidate).prediction || {}), quality: FM.recipeQuality(data, candidate) }), at);
      } catch (e) {
        res.checks.push({ id: 'validation', status: 'FAIL', detail: e.message + '; run python3 build.py and redeclare the cohort with the rebuilt identity before capture' });
        res.bad_input = true;
      }
    }
    // the recipe fields the planner keys on travel with the gate output, so a ledger row read later shows what was predicted
    const carried = Object.fromEntries(['engine_build', 'banks_experts', 'ram_tier_gib'].filter(k => r[k] !== undefined).map(k => [k, r[k]]));
    // a many-agent recipe's prediction (check prediction_first) travels as a field of its own, and the serving priors that apply by id
    const pf = res.checks.find(c => c.id === 'prediction_first');
    outAll.push({ id: r.id, label: r.label, box: r.box, model: r.model, engine: r.engine, ...carried, paths_resolved: here, checks: res.checks.map(c => ({ id: c.id, status: c.status, detail: c.detail })), notes: res.notes, facts: res.facts,
      prediction, agent_prediction: pf ? pf.pred : undefined, priors: (res.priors || []).map(p => p.id) });
    if (!args.includes('--json')) {
      console.log(`== ${r.id || '(no id)'}: ${r.label || ''} [${r.box} / ${r.model} / ${r.engine}]` + (here ? ' (paths resolved on this box)' : ' (paths taken as given: run on the box to resolve symlinks)'));
      res.checks.forEach(c => console.log(`  ${c.status.padEnd(7)} ${c.id.padEnd(9)} ${c.detail}`));
      if (pr) console.log('  predict ' + ACC.fmtPrediction(pr));
      if (pr && pr.evidence) pr.evidence.forEach(e => console.log('  trust   ' + FM.fmtRollup(e)));
      if (pf) console.log('  agents  ' + (pf.pred ? `n=${pf.pred.n}: useful ${pf.pred.useful_tps.toFixed(1)} tok/s, ${pf.pred.binding.toUpperCase()}-BOUND, F ${pf.pred.fresh} (${pf.pred.basis}${pf.pred.profile ? ', profile ' + pf.pred.profile : ''}, ${pf.pred.fresh_tag})` : 'NO PREDICTED BINDING TERM (check prediction_first)'));
      (res.priors || []).forEach(p => console.log(`  prior   ${p.id}: ${FM.fmtPrior(p)} [${p.tag}] ${p.src}`));
      res.notes.forEach(n => console.log('  note: ' + n));
    }
    // what the gate could not judge: UNKNOWN checks and speeds it has no number for; GO never covers them (a behaviour recipe
    // predicts no speed: its levers are judged, its speed is the base recipe's)
    const gap = [...res.checks.filter(c => c.status === 'UNKNOWN').map(c => c.id),
      ...(r.kind === 'behaviour' ? [] : !pr || pr.status !== 'PREDICTED' ? ['speed UNMODELLED'] : Number.isFinite(pr.prefill_tps) ? [] : ['prefill UNMODELLED'])];
    gaps.push(...gap);
    // --strict holds on anything unjudged: an UNKNOWN check or a speed the planner has no number for
    const s = res.bad_input ? 2 : res.checks.some(c => c.status === 'FAIL') ? 1 : (args.includes('--strict') && gap.length) ? 3 : 0;
    if (s === 2 || (s === 1 && worst !== 2) || (s === 3 && worst === 0)) worst = s;
  }
  if (args.includes('--json')) fs.writeSync(1, JSON.stringify(outAll.length === 1 ? outAll[0] : outAll, null, 1) + '\n');
  else console.log(`verdict: ${['GO (no FAIL)', 'REFUSE (a hard check FAILs)', 'BAD INPUT', 'HOLD (not judged, with --strict)'][worst]}` +
    (gaps.length ? `; not judged, so not passed: ${[...new Set(gaps)].join(', ')}` : ''));
  process.exit(worst);
}

FM.applyCal(data);

// node report.js --demo-box [--base-usd 100] [--json]
if (args.includes('--demo-box')) {
  const i = args.indexOf('--base-usd');
  const plan = FM.demoBox(data, i < 0 ? undefined : Number(args[i + 1]));
  if (args.includes('--json')) fs.writeSync(1, JSON.stringify(plan, null, 1) + '\n');
  else {
    const fmt = x => `${x.mid.toFixed(2)} [${x.low.toFixed(2)},${x.high.toFixed(2)}]`;
    console.log(`Qwen4-35B on Dell 3620 · $${plan.base} base · estimates, not launch checks\n${plan.scope}`);
    console.log('card / layout | USD | solo tok/s | four total | prompt tok/s (tokens) | W | $/(tok/s) solo | four');
    for (const r of plan.rows) {
      const label = `${r.card} / ${r.layout}`;
      if (!r.one) { console.log(label, r.status, r.why); continue; }
      const solo = r.one_forecast ? `seen ${fmt(r.one)}; forecast ${fmt(r.one_forecast)} (${r.solo_error_pct}% high)` : fmt(r.one);
      console.log([label, r.price.toFixed(2), solo, fmt(r.four), `${fmt(r.prompt)} (${r.prompt_tokens})`,
        fmt(r.watts), fmt(r.usd_one), fmt(r.usd_four)].join(' | '));
    }
    for (const c of plan.checks) console.log(c.heldOut ? 'Frozen' : 'Replay', c.label, fmt(c.original), 'saw', c.observed, c.status,
      c.status === 'OUT' ? 'revised ' + fmt(c.revised) : '');
    console.log(plan.trial + '\n--json includes per-metric sources, memory and recipe fields.');
  }
  process.exit(0);
}

// ---------- summit paths: node report.js --paths [--json] ----------
if (args.includes('--paths')) {
  const FP = require('./src/paths.js');
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(data.paths, null, 1) + '\n'); process.exit(0); }
  console.log(FP.text(data));
  process.exit(0);
}

// ---------- external validation: node report.js --external [--json] ----------
// our physics on each community row (runs/external.jsonl, MEASURED-BY-THEM = inferred) and the gap per hardware class
if (args.includes('--external')) {
  const S = FM.externalSummary(data);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify({ rows: S.rows.map(r => ({ id: r.id, hw_class: r.hw_class, status: r.status, why: r.why, placement: r.placement, ours: r.decode_tps, theirs: r.measured, err: r.err })), by_class: S.by_class, by_class_placement: S.by_class_placement, unmodelled: S.unmodelled }, null, 1) + '\n'); process.exit(0); }
  const L = FM.fmtExternal(S), miss = data.external.rows.filter(r => r.missing.length);
  console.log('external rows: ' + S.rows.length + ' (' + data.external.file + '; every row is inferred: a validation set, never a fitted term)');
  L.rows.forEach(x => console.log('  ' + x));
  console.log('per hardware class:'); L.by_class.forEach(x => console.log('  ' + x));
  console.log('per class and placement:'); L.by_class_placement.forEach(x => console.log('  ' + x));
  console.log('rows with undeclared fields: ' + miss.length + ' of ' + data.external.rows.length + ' (' + miss.map(r => r.id + ' [' + r.missing.join(' ') + ']').slice(0, 5).join('; ') + (miss.length > 5 ? '; ...' : '') + ')');
  process.exit(0);
}

// ---------- dense model with no planner entry: node report.js --dense SPEC.json [--knobs JSON] [--kv-read-eff X] [--json] ----------
// FM.predictDense per quant x box (placement over the cards, then DRAM; decode at each spec depth); harvest renders the rows
const dni = args.indexOf('--dense');
if (dni >= 0) {
  const spec = JSON.parse(fs.readFileSync(args[dni + 1], 'utf8')), ki = args.indexOf('--knobs'), ei = args.indexOf('--kv-read-eff');
  const rows = FM.predictDenseAll(data, spec, { knobs: ki >= 0 ? JSON.parse(args[ki + 1]) : {}, kvReadEff: ei >= 0 ? Number(args[ei + 1]) : undefined });
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(rows, null, 1) + '\n'); process.exit(0); }
  console.log('dense plan: ' + spec.model + ' (' + spec.arch + '), ctx ' + spec.ctx + ', KV ' + (spec.kv_type || 'f16'));
  rows.forEach(r => console.log('  ' + r.quant + ' ' + r.box + ': ' + (r.status === 'PREDICTED' ? r.decode.map(x => x.tps.toFixed(1) + ' at ' + x.depth).join(', ') + ' tok/s; GPU layers ' + r.layers_gpu + ', CPU ' + r.layers_cpu + (r.displaces || []).map(d => '; displaces ' + d.what + ' on ' + d.card).join('') : r.why)));
  process.exit(0);
}

// ---------- dense-path calibration: node report.js --dense-cal [--json] ----------
// FM.denseCalReport: the terms fitted from data/dense-cal.json, then every point predicted on the plain line (before) and with them (after)
if (args.includes('--dense-cal')) {
  const R = FM.denseCalReport(data);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(R, null, 1) + '\n'); process.exit(0); }
  const pct = x => x === null || x === undefined ? '-' : (x >= 0 ? '+' : '') + (100 * x).toFixed(0) + ' %';
  console.log('dense-path calibration (data/dense-cal.json)');
  R.terms.forEach(t => console.log('  ' + t.id + ' = ' + (t.v === null ? 'UNKNOWN' : +t.v.toFixed(4)) + ' [' + t.tag + ']'));
  console.log('  stated error base (largest holdout miss): ' + Object.keys(R.base_err).map(b => b + ' ' + (100 * R.base_err[b]).toFixed(1) + ' %').join(', '));
  console.log('| point | use | card | depth | measured tok/s | before | err | after | err |');
  console.log('|---|---|---|---:|---:|---:|---:|---:|---:|');
  R.rows.forEach(r => console.log('| ' + r.id + ' | ' + r.use + ' | ' + r.card + ' | ' + r.depth + ' | ' + r.measured + (r.measured_scaled ? ' (x power: ' + r.measured_scaled.map(x => x.toFixed(1)).join('-') + ')' : '') +
    ' | ' + (r.before ? r.before.toFixed(1) : '-') + ' | ' + pct(r.err_before) + ' | ' + (r.after ? r.after.toFixed(1) : '-') + ' | ' + pct(r.err_after) + ' |'));
  process.exit(0);
}

// ---------- screening rounds: node report.js --screen [--json] ----------
// every quality-round row (runs/screen.jsonl) against its model's card conditions (data/cards): the verdict-ready check,
// each departure, and any keep/delete verdict the round gave on a run that was not verdict-ready
if (args.includes('--screen')) {
  const S = FM.screenChecks(data);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(S.map(x => ({ id: x.row.id, card: x.row.card, arm: x.row.arm, shapes: x.row.shapes, settings: x.row.settings, check: x.check })), null, 1) + '\n'); process.exit(0); }
  console.log(`screening runs: ${S.length} (${data.screen.file}); verdict-ready refuses a keep/delete verdict over ${(100 * v(data.checks.verdict_ready.shape_rate_max)).toFixed(0)} % failure shapes or a card departure without a recorded best-config sweep`);
  S.forEach(({ row, check }) => {
    console.log(`== ${row.id} [${row.card} on ${row.box} / ${row.engine}]${row.verdict ? ' verdict given: ' + row.verdict.call : ''}`);
    console.log(`  ${check.status.padEnd(7)} ${check.detail}`);
    if (check.refused) console.log(`  REFUSED  the ${row.verdict.call} verdict waits for a run under the card conditions or a best-config sweep (${row.verdict.src})`);
  });
  const cs = Object.keys(data.cards).filter(k => !S.some(x => x.row.card === k));
  if (cs.length) console.log('cards with no screening run: ' + cs.map(k => k + ' (' + data.cards[k].name + ')').join(', '));
  process.exit(0);
}

// ---------- batch window: node report.js --window [CONFIG] [--agents N] [--xfloor K] [--bw GBS] [--stages S] [--anchor ID | --no-anchor] [--source ubench] [--propose LEVER] [--json] ----------
// The bottom-up cost of one batched-decode window per pipeline stage (data.window, src/model.js win*): the calibration and its
// errors, tok/s per agent count, the bottleneck stage's largest terms, the lever table (each kernel class at k x its bandwidth
// floor, ranked by tok/s at the plan's agents; the layer-split rebalance; the unmeasured extras) and the what-ifs. A measured
// profile in the config is the source of the plan and the levers; the ubench classes are the fallback (--source ubench)
const wi = args.indexOf('--window');
if (wi >= 0) {
  const W0 = data.window || { configs: {} }, num = f => { const i = args.indexOf(f); return i >= 0 ? Number(args[i + 1]) : undefined; };
  const key = args[wi + 1] && !args[wi + 1].startsWith('--') ? args[wi + 1] : W0.default;
  if (!key || !W0.configs[key]) { console.log('batch window: no config ' + (key || '') + ' in this build (data/window/*.json; configs: ' + (Object.keys(W0.configs).join(', ') || 'none') + ')'); process.exit(key ? 2 : 0); }
  const R = FM.winReport(data, key, { agents: num('--agents'), xfloor: num('--xfloor'), bw: num('--bw'), stages: num('--stages'), anchor: args.includes('--no-anchor') ? null : (args.indexOf('--anchor') >= 0 ? args[args.indexOf('--anchor') + 1] : undefined), source: args.indexOf('--source') >= 0 ? args[args.indexOf('--source') + 1] : undefined, propose: args.indexOf('--propose') >= 0 ? args[args.indexOf('--propose') + 1] : undefined }), W = W0.configs[key];
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(R, null, 1) + '\n'); process.exit(0); }
  if (R.status === 'UNKNOWN') { console.log('batch window: UNKNOWN: ' + R.why); process.exit(0); }
  if (args.includes('--propose')) {
    if (!R.template) { console.log('no lever named ' + args[args.indexOf('--propose') + 1] + '; levers: ' + R.levers.levers.concat(R.levers.unmeasured).map(x => x.lever).join(', ')); process.exit(2); }
    console.log('// a proposal for ' + R.template.model.lever + ': fill the blanks and add it to the config\'s proposals (the model and gate fields are for reading)');
    fs.writeSync(1, JSON.stringify(R.template, null, 1) + '\n'); process.exit(0);
  }
  const f = R.fit, K = f.K, ms = xs => xs.map(x => x.toFixed(2)).join('/'), pct = x => (x === null ? '-' : (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %');
  const tps = x => x.toFixed(1), sp = s => s.map(([a, b]) => a + '-' + b).join(' | ');
  console.log(`batch window: ${R.label}`);
  console.log(`  ubench: ${W.ubench.src}; ${W.ubench.classes.length} kernel classes over ${W.ubench.measured_layers} layers (${Object.entries(W.ubench.kinds).map(([k, c]) => c + ' ' + k).join(', ')}); floor at ${W.ubench.floor_rows} rows / ${FM.v(W.ubench.floor_gbs)} GB/s`);
  console.log(`  spec: ${W.spec.src}; ${W.layers.length} layers (${W.layers.filter(x => x.from === 'model').length} kinds from the model's layer list)` + (R.unmeasured_kinds.length ? `; kinds the ubench did not measure: ${R.unmeasured_kinds.join(', ')}` : ''));
  console.log(`calibration (FIT on ${f.equations} stage times, ${f.free} free constants${f.equations <= f.free ? ': exact in sample by construction' : ''}): ${K.omega_us.toFixed(1)} us taken off each isolated launch; gamma ${K.gamma.toFixed(2)} (${W.settings.gamma.tag}); routing share ${K.phi}; ` +
    W.extras.map(e => `${e.id} ${K.extras[e.id].toFixed(3)} ms${e.per === 'row' ? ' a row' : ''}`).join(', ') + `; pipeline eta ${K.eta.toFixed(4)}`);
  f.residuals.forEach(r => console.log(`  ${r.use.padEnd(5)} ${r.id} (${r.agents} agents, ${r.rows} rows a window${r.change ? '; ' + r.change : ''}): stage ms measured ${ms(r.stage_meas)}` +
    (r.use === 'law' ? '' : `, predicted ${ms(r.stage_pred)} (${r.stage_err.map(pct).join(', ')})`) + (r.tps_meas === null ? '' : `; tok/s measured ${tps(r.tps_meas)}` + (r.tps_pred === null ? '' : `, predicted ${tps(r.tps_pred)} (${pct(r.tps_err)})`) + `, law on the measured stages ${tps(r.law_pred)} (${pct(r.law_err)})`)));
  const p1 = x => (x === null ? '-' : x.toFixed(2) + ' %');
  console.log(`  error: stage ms max |err| fit ${p1(f.stage_fit_max_abs_pct)}, check ${p1(f.stage_check_max_abs_pct)}; tok/s fit ${p1(f.tps_fit_max_abs_pct)}, check ${p1(f.tps_check_max_abs_pct)}; pipeline law ${p1(f.law_max_abs_pct)}`);
  R.phis.forEach(x => console.log(`  routing share ${x.phi}: refit ${x.K.omega_us.toFixed(1)} us, ${W.extras.map(e => e.id + ' ' + x.K.extras[e.id].toFixed(3)).join(', ')}; plan ${tps(x.plan.total)} tok/s`));
  const g = R.gamma_variant;
  console.log(`  kernel-scale reading (gamma fitted ${g.fit.K.gamma.toFixed(2)}, ${g.fit.K.omega_us.toFixed(1)} us, extras ${W.extras.map(e => e.id + ' ' + g.fit.K.extras[e.id].toFixed(3)).join(', ')}; check tok/s ${p1(g.fit.tps_check_max_abs_pct)}): top levers ` + g.levers.slice(0, 4).map(x => `${x.lever} ${tps(x.total)}`).join('; '));
  const PF = R.profile;
  if (PF) {
    console.log(`profile: ${W.profile.src}; ${PF.rows} rows a window at point ${PF.point}; term sums ${ms(PF.term_sum_ms)} ms (the profile's totals ${ms(PF.totals_ms)}), gap (${W.profile.gap.label}) ${ms(PF.gap_ms)} ms; terms follow ${FM.v(W.profile.rows_basis)} row curves (${W.profile.rows_basis.tag})`);
    PF.checks.forEach(r => console.log(`  ${r.use.padEnd(7)} ${r.id} (${r.agents} agents, ${r.rows} rows a window): stage ms measured ${ms(r.stage_meas)}, predicted ${ms(r.stage_pred)} (${r.stage_err.map(pct).join(', ')})` +
      (r.tps_meas === null ? '' : `; tok/s measured ${tps(r.tps_meas)}, predicted ${tps(r.tps_pred)} (${pct(r.tps_err)})`)));
  }
  console.log(`source of the plan and levers: ${R.source === 'profile' ? 'the measured profile (--source ubench for the ubench classes)' : 'the ubench classes' + (PF ? ' (--source ubench)' : '')}`);
  if (R.anchor && R.source === 'ubench') console.log(`anchored on ${R.anchor.id} (its measured stage times; offsets ${ms(R.anchor.offset_ms)} ms a row on the first/last stage hold what changed since the ubench): plan, levers and what-ifs start there (--no-anchor for the bare model, --anchor ID for another point)`);
  const P = R.plan;
  console.log(`plan: ${P.N} agents in ${P.groups} row groups, ${P.rows} rows a window, split ${sp(P.split)}: stage ms ${ms(P.stage_ms)}, bottleneck stage ${P.bottleneck + 1}; ${tps(P.total)} tok/s in total, ${P.per_agent.toFixed(2)} per agent`);
  console.log('  bottleneck stage, largest terms (ms a window): ' + R.top.slice(0, 6).map(x => `${x.class} ${x.ms.toFixed(2)}`).join('; '));
  console.log('  agents: ' + R.agents.map(a => `${a.N}: ${tps(a.total)} (${a.per_agent.toFixed(1)} each; stages ${ms(a.stage_ms)})${a.beyond_grid ? ' [rows past the ubench grid]' : ''}`).join('; '));
  const L = R.levers;
  console.log(`levers at ${L.xfloor}x floor (${L.source === 'profile' ? 'each term group at k x its mapped classes\' floor' : 'in the graph'}; never below ${FM.v(W.settings.graph_launch_us)} us a launch), tok/s at ${L.agents} agents (now ${tps(L.now.total)}; with the split rebalanced ${tps(L.rebalanced.total)} at ${sp(L.rebalanced.split)}):`);
  const tag = a => a.id + ' ' + a.outcome + (a.repaired_by.length ? '>' + a.repaired_by.join('+') : '');
  const tried = name => (R.evidence[name] || []).filter(a => !a.engine_wide).map(tag).join(', ') || '-';
  const wide = (W.attempts || []).filter(a => !a.network_recipe && a.classes.includes('*'));
  if (wide.length) console.log('  tried on every kernel lever (engine-wide, not repeated in the column): ' + wide.map(a => tag(Object.assign({ repaired_by: W.attempts.filter(b => b.repairs === a.id).map(b => b.id) }, a))).join(', '));
  console.log(`  rank  lever                                 kind     ${L.source === 'profile' ? 'x floor now      ' : 'x floor iso/graph'}  ms in stages     tok/s  (gain)    rebalanced  ` + FM.v(W.settings.lever_xfloor_grid).map(x => x + 'x').join('/').padEnd(17) + 'tried (attempt outcome>repaired by)');
  const xf = x => (x.xfloor_iso !== undefined ? x.xfloor_iso + '/' + (x.xfloor_graph === null ? '-' : x.xfloor_graph.toFixed(1)) : x.xfloor_now !== undefined ? x.xfloor_now.toFixed(2) : '');
  L.levers.forEach((x, i) => console.log(`  ${String(i + 1).padStart(4)}  ${x.lever.padEnd(37)} ${String(x.kind === null ? 'all' : x.kind).padEnd(9)}` +
    `${xf(x).padEnd(19)}` +
    `${(x.saved_ms ? x.saved_ms.map(y => '-' + y.toFixed(2)).join('/') : x.ms_in_stage ? ms(x.ms_in_stage) : ms(x.stage_ms)).padEnd(16)} ${tps(x.total).padStart(6)} (${(x.gain >= 0 ? '+' : '') + x.gain.toFixed(1)})`.padEnd(10) +
    `  ${tps(x.total_rebalanced).padStart(8)}    ${(x.grid ? x.grid.map(y => y.total.toFixed(0)).join('/') : '').padEnd(17)}${tried(x.lever)}`));
  console.log(`  ${L.source === 'profile' ? 'no floor' : 'unmeasured'} (priced at ${100 * FM.v(W.settings.extra_lever_share)} % off): ` + L.unmeasured.map(x => `${x.lever} ${ms(x.ms_in_stage)} ms -> ${tps(x.total)} (rebalanced ${tps(x.total_rebalanced)})`).join('; '));
  const A = W.attempts || [];
  if (A.length) {
    console.log(`attempts (what was already tried; the evidence graph behind the tried column; engine rows read from the ledger):`);
    A.forEach(a => console.log(`  ${a.id.padEnd(4)} ${a.outcome.padEnd(8)} ${a.scope.padEnd(12)}${a.label}: ${a.action}` + (a.parent ? `; parent ${a.parent}` : '') + (a.repairs ? `; repairs ${a.repairs}` : '') +
      (A.some(b => b.repairs === a.id) ? `; repaired by ${A.filter(b => b.repairs === a.id).map(b => b.id).join(', ')}` : '') +
      (a.tps ? `; ${Object.entries(a.tps).map(([k, x]) => k + ' ' + FM.v(x)).join(', ')} tok/s; sanity ${a.sanity === null ? 'unknown' : FM.v(a.sanity) === true ? 'passed' : FM.v(a.sanity) === false ? 'none' : 'unknown'}` : '') + (a.result ? `; ${a.result}` : '')));
  }
  if (R.ubench_levers) console.log('  the ubench reading of the levers (the fallback; anchored): ' + R.ubench_levers.slice(0, 6).map(x => `${x.lever} ${tps(x.total)}`).join('; '));
  const FR = R.frontier;
  if (FR) {
    console.log(`against the frontier ${FR.label} (${tps(FR.tps)} tok/s measured, split ${sp(FR.split)}; noise ${FR.noise_pct} %): each lever's modelled gain on its rebalanced split applied to the frontier; no-floor rows at the share off:`);
    FR.rank.slice(0, 10).forEach((x, i) => console.log(`  ${String(i + 1).padStart(4)}  ${x.lever.padEnd(37)} ${tps(x.at_frontier).padStart(6)} (${(x.gain_pct >= 0 ? '+' : '') + x.gain_pct.toFixed(1)} %)${x.inside_noise ? ' inside noise' : ''}${x.no_floor ? ' [no floor]' : ''}; tried ${x.tried ? Object.entries(x.tried).map(([k, n]) => n + ' ' + k).join(', ') : 'never'}`));
    if (FR.gate) console.log(`  correctness gate (nothing is accepted before it; ${FR.gate.src}):\n` + FR.gate.steps.map((g, i) => `    ${i + 1}. ${g}`).join('\n'));
  }
  if (R.network.length) {
    console.log('shared kernel/network frontier: ' + (FR ? FR.shared_rank.length : 0) + ' comparable rows; one-box headline unchanged');
    (FR ? FR.candidates : R.network).forEach(x => console.log('  ' + (x.eligible ? tps(x.at_frontier) : 'UNRANKED') + ' ' + x.lever + ' [' + x.status + '] ' + (x.comparison ? x.comparison.why.join('; ') : '') + (x.checks ? '; ' + x.checks.map(c => c.id + ' ' + c.status).join(', ') : '')));
  }
  if (R.proposals.length) {
    console.log('proposals (node report.js --window --propose LEVER prints a blank one; dedup: same mechanism key + same action = duplicate, same key = related):');
    R.proposals.forEach(p => console.log(`  ${p.id} [${p.dedup}${p.prior.length ? ': ' + p.prior.map(x => x.id + ' ' + x.outcome).join(', ') : ''}] ${p.lane}: ${p.mechanism.key}: ${p.action} (${p.evidence})` +
      (p.expected ? `; expected ${tps(p.expected.total)} tok/s (${(p.expected.gain >= 0 ? '+' : '') + p.expected.gain.toFixed(1)}; rebalanced ${tps(p.expected.total_rebalanced)}) via ${p.expected.lever}` : '; no lever matches its classes') +
      `\n      reuses: ${(p.reuse || []).join('; ') || '-'}; explores: ${p.exploration || '-'}; prior attempts on its targets: ${p.evidence_on_targets.map(a => a.id + ' ' + a.outcome).join(', ') || 'none'}` +
      `\n      cheapest test: ${p.test}; falsifier: ${p.falsifier}`));
  }
  console.log(`what-if, cards (the config's stages, each card's bandwidth; kernel efficiency carried over, extras, waits and the gap unchanged: ESTIMATE): ` + R.whatif.cards.map(c => `${c.name} ${c.bw} GB/s: ${tps(c.step.total)} (rebalanced ${tps(c.rebalanced.total)}); top levers ${c.levers.join(', ')}`).join('; '));
  console.log(`what-if, stages (one card each, as many row groups as the config's ratio, split rebalanced; extra hand-offs unpriced, VRAM not checked): ` + R.whatif.stages.map(s => `${s.split.length}: ${tps(s.total)} tok/s (${s.rows.toFixed(1)} rows, ${sp(s.split)}, stage ms ${ms(s.stage_ms)})`).join('; '));
  process.exit(0);
}

// ---------- agents vs speed: node report.js --curve [RUN_ID | all] [--min X] [--second X] [--max N] [--json] ----------
// Per config (ledger rows with aggregate tok/s at two or more agent counts, pooled by box/model/engine/build/flags/ctx; data.curves,
// src/model.js curve*): the fitted window law, total and per-agent tok/s from 1 to --max agents, the largest agent count with
// each agent at >= --min tok/s (headline) and >= --second, the asymptotic total, the host-memory ceiling and tok/s per watt.
// No RUN_ID: the default config (the window frontier's run). all: one line per config. A RUN_ID picks the config holding that run
const cvi = args.indexOf('--curve');
if (cvi >= 0) {
  const C = data.curves, num = f => { const i = args.indexOf(f); return i >= 0 ? Number(args[i + 1]) : undefined; };
  const opts = { min: num('--min'), second: num('--second'), max: num('--max') };
  const want = args[cvi + 1] && !args[cvi + 1].startsWith('--') ? args[cvi + 1] : null;
  const t1 = x => x.toFixed(1), pct = x => (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %';
  if (want === 'all') {
    const all = FM.curveReports(data, opts);
    if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(all.map(r => Object.assign({}, r, { cfg: r.cfg.id, fit: r.ok ? { A: r.fit.A, B: r.fit.B, err_max: r.fit.err_max, win: r.fit.win } : { why: r.why } })), null, 1) + '\n'); process.exit(0); }
    // measured-range readouts first (an extrapolated headline sits past every agent count the runs measured), each by its total
    const ok = all.filter(r => r.ok).sort((a, b) => a.headline.extrapolated - b.headline.extrapolated || b.headline.total - a.headline.total), S = C.settings;
    console.log(`agents vs speed: ${all.length} configs from the ledger, ${ok.length} with a curve; most agents at >= ${v(S.min_each_tps)} tok/s each (total there; x = past the largest measured count, m = past the host-memory ceiling), at >= ${v(S.second_each_tps)}, the asymptotic total, the host-memory ceiling (slots), the fit's max error, tok/s per W at the headline (measured.${v(S.power_field)})`);
    const mk = h => (h.extrapolated ? 'x' : ' ') + (h.past_host ? 'm' : ' ');
    const pw = x => x ? ` ${x.toFixed(3)} tok/s per W` : '';
    ok.forEach(r => console.log(`  ${String(r.headline.n).padStart(3)} @ ${t1(r.headline.total).padStart(6)}${mk(r.headline)} ${String(r.second.n).padStart(3)} @ ${t1(r.second.total).padStart(6)}${mk(r.second)} asym ${t1(r.asymptote).padStart(6)}  host ${r.host.ceiling === null ? '  ?' : String(r.host.ceiling).padStart(3)}  fit ${(100 * r.fit.err_max).toFixed(1).padStart(4)} %${r.fit_warn ? '!' : ' '} measured n ${[...new Set(r.fit.pts.map(p => p.n))].join('/')}${pw(r.headline.tps_per_w)}  ${r.cfg.id}`));
    all.filter(r => !r.ok).forEach(r => console.log(`  no curve: ${r.cfg.id}: ${r.why}; host ${r.host.ceiling === null ? '?' : r.host.ceiling}${r.power.map(p => `; n=${p.n} ${t1(p.tps)} @ ${t1(p.watts)} W${pw(p.tps_per_w)}`).join('')}`));
    process.exit(0);
  }
  const c = want ? C.configs.find(x => x.runs.indexOf(want) >= 0 || x.id === want) : C.configs.find(x => x.key === C.default);
  if (!c) { console.log('agents vs speed: ' + (want ? 'no config holds run ' + want : 'no default config') + ' (node report.js --curve all lists them)'); process.exit(want ? 2 : 0); }
  const R = FM.curveReport(data, c, opts);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(Object.assign({}, R, { fit: R.ok ? Object.assign({}, R.fit, { at: undefined }) : R.fit }), null, 1) + '\n'); process.exit(0); }
  console.log(`agents vs speed: ${c.label}`);
  console.log('  these totals are decode capacity from synthetic short-prompt runs, not agent throughput: node report.js --workload ' + c.id + ' adds prefill');
  console.log(`  ${c.box} ${c.model} ${c.engine}; ${v(c.groups)} batch group${v(c.groups) > 1 ? 's' : ''} (${c.groups.src}), ${v(c.stages)} stage${v(c.stages) > 1 ? 's' : ''} (${c.stages.src}), ${c.slots ? v(c.slots) + ' slots' : c.slots_each_point ? 'one server per agent count (--batch n)' : 'slots not given'}; runs ${c.runs.join(', ')}`);
  console.log('  measured: ' + c.points.map(p => `n=${p.n} ${t1(v(p.tps))}${p.used ? '' : ' (not fitted: ' + p.why + ')'}${p.watts ? ' at ' + t1(v(p.watts)) + ' W' : ''}`).join('; '));
  (R.contention || []).forEach(x => {
    console.log('  read contention ' + x.run + ': decode while reading ' + v(x.decode_while_reading_tps) + ' tok/s per stream; client TTFT seconds ' + JSON.stringify(v(x.client_ttft_s)) + ' (queue/requeue included)');
    console.log('    native processing sum ' + (v(x.native_processing_sum_s) === null ? 'UNKNOWN' : v(x.native_processing_sum_s) + ' s') + (x.native_processing_sum_s.statistic ? ' (' + x.native_processing_sum_s.statistic + ')' : '') + '; per-arrival wait correlation UNPROVED; invalid training: ' + x.invalid_training_fields.join(', '));
    console.log('    ' + x.baseline_limit + '; ' + x.native_processing_sum_s.src);
  });
  if (!R.ok) { console.log('  no curve: ' + R.why); process.exit(0); }
  const f = R.fit;
  console.log(`  fit (FIT): n / total = ${f.A.toPrecision(4)} x max(G, S) + ${f.B.toPrecision(4)} x max(G, S) x n / G; max |err| ${(100 * f.err_max).toFixed(1)} % ` + f.errs.map(e => `(n=${e.n} ${t1(e.meas)} vs ${t1(e.pred)}, ${pct(e.err)})`).join(' '));
  if (R.fit_warn) console.log(`  WARNING: the fit misses a measured point by more than ${v(C.settings.fit_warn_pct)} %: the points do not follow the window law well (a step in the kernels, or mixed conditions)`);
  if (f.win) console.log(`  stage window (READ from the run notes, slowest stage): ` + f.win.pts.map(x => `n=${x.n} r=${x.r} ${x.t.toFixed(2)} ms, eff ${x.eff.toFixed(3)}`).join('; ') + (f.win.a !== null ? `; t(r) = ${f.win.a.toFixed(2)} + ${f.win.b.toFixed(3)} x r ms` : '') + `; mean eff ${f.win.eff.toFixed(3)}`);
  const H = R.headline, I = R.headline_in_memory, S2 = R.second, hc = R.host;
  const w = x => x.watts ? `; ${t1(x.watts.w)} W (${x.watts.tag}), ${x.tps_per_w.toFixed(2)} tok/s per W` : '';
  console.log(`  HEADLINE: ${H.n}${H.at_max ? '+' : ''} agents at >= ${R.min} tok/s each, ${t1(H.total)} tok/s total (${t1(H.each)} each)${H.extrapolated ? ', extrapolated past the measured counts' : ''}${H.past_host ? `, PAST the host-memory ceiling` : ''}${w(H)}`);
  if (I) console.log(`  within host memory: ${I.n} agents, ${t1(I.total)} tok/s total (${t1(I.each)} each)${w(I)}`);
  console.log(`  at >= ${R.second_min} tok/s each: ${S2.n} agents, ${t1(S2.total)} tok/s total${w(S2)}`);
  console.log(`  asymptotic total (agents without limit): ${t1(R.asymptote)} tok/s`);
  console.log(`  host-memory ceiling: ` + (hc.ceiling === null ? `unknown (${hc.first_over ? hc.first_over.detail : 'no check'})` : hc.all_fit ? `all ${R.max} slots fit` : `${hc.ceiling} slots (at ${hc.first_over.n}: ${hc.first_over.status}: ${hc.first_over.detail.slice(0, 260)}...)`) + (hc.with_lend_drop !== undefined ? `; ${hc.with_lend_drop} with STRATA_STAGE_LEND_DROP=1 (serving.stage_lend_drop)` : ''));
  if (R.power.length) console.log('  power: ' + R.power.map(p => `n=${p.n} ${t1(p.watts)} W, ${p.tps_per_w.toFixed(2)} tok/s per W`).join('; '));
  else console.log(`  power: no watts recorded for these runs (measured.${v(C.settings.power_field)})`);
  const pick = new Set(v(C.settings.table_n).concat([H.n, S2.n, I ? I.n : 0, hc.ceiling || 0]).filter(n => n >= 1 && n <= R.max));
  console.log('      n   total  each  ' + ['', 'measured'].join(''));
  R.rows.filter(r => pick.has(r.n)).forEach(r => console.log(`  ${String(r.n).padStart(5)} ${t1(r.total).padStart(7)} ${t1(r.each).padStart(5)}  ${[r.measured.map(m => t1(m.tps) + (m.used ? '' : '*')).join('/'), r.extrapolated ? 'extrapolated' : '', r.beyond_slots ? 'needs --batch ' + r.n : '', r.fits_host === false ? 'over host memory' : '', r.n === H.n ? '<- headline' : '', r.n === S2.n ? '<- >= ' + R.second_min + ' each' : ''].filter(Boolean).join(', ')}`));
  process.exit(0);
}

// ---------- every weight resident, one server per card: node report.js --resident RECIPE.json [--n 1,4,8] [--json] ----------
// a recipe with a resident_plan block (no synthetic curve, no real-agent row needed): decode and prefill from the card and
// measured decode anchors, the agents split over the instances, each instance's share replayed by the per-turn model
const rsi = args.indexOf('--resident');
if (rsi >= 0) {
  const rec = JSON.parse(fs.readFileSync(args[rsi + 1], 'utf8')), ni = args.indexOf('--n'), ns = ni >= 0 ? args[ni + 1].split(',').map(Number) : [1, 4, 8];
  if (!rec.resident_plan) { console.log(args[rsi + 1] + ': no resident_plan block'); process.exit(2); }
  // --set k=v[,k=v]: a lever scenario: each value replaces (or adds, for FM.RESIDENT_LEVERS) one resident_plan input, tagged LEVER
  const si = args.indexOf('--set'), sets = si >= 0 ? args[si + 1].split(',').map(x => x.split('=')) : [];
  sets.forEach(([k, x]) => {
    if (!rec.resident_plan.inputs[k] && !FM.RESIDENT_LEVERS.includes(k)) { console.log('--set ' + k + ': not a resident_plan input or lever (' + FM.RESIDENT_LEVERS.join(', ') + ')'); process.exit(2); }
    const val = x === 'true' ? true : x === 'false' ? false : x === undefined || x.trim() === '' ? NaN : Number(x);
    if (typeof val === 'number' && !Number.isFinite(val)) { console.log('--set ' + k + '=' + x + ': not a number or true/false'); process.exit(2); }
    rec.resident_plan.inputs[k] = { v: val, tag: 'LEVER', src: 'LEVER: --set ' + k + '=' + x };
  });
  const P = FM.residentAgentPlan(data, rec, ns), t1 = x => x === null || x === undefined ? '?' : x.toFixed(1);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(Object.assign({ recipe: rec.id }, P), null, 1) + '\n'); process.exit(0); }
  console.log(`resident plan ${rec.id}: effective read ${t1(P.terms.bw_eff_gbs)} GB/s, launch ${P.terms.layer_ms.toFixed(4)} ms a layer (fit on the decode anchors), prefill ${t1(P.prefill.v)} tok/s (${P.prefill.src})`);
  console.log('      n  turns/agent-min  useful tok/s/agent  total  decode/request  card decode at slots  binding per instance  solo shares (decode / prefill / gap)');
  P.rows.forEach(r => console.log(r.status !== 'MODEL' ? `  ${r.n}: UNMODELLED: ${r.why}` : `  ${String(r.n).padStart(5)} ${t1(r.turns_per_agent_min).padStart(16)} ${t1(r.useful_tps_per_agent).padStart(19)} ${t1(r.useful_tps_total).padStart(6)} ${t1(r.decode_per_request).padStart(15)} ${r.decode_card_at_slots.map(t1).join(', ').padStart(20)}  ${r.binding.join(', ').padEnd(20)}  ${[r.share.decode, r.share.prefill, r.share.gap].map(x => (100 * x).toFixed(0) + '%').join(' / ')}`));
  console.log('  inputs: ' + Object.entries(rec.resident_plan.inputs).map(([k, x]) => k + ' [' + x.tag + (String(x.src).startsWith('ASSUMPTION') ? ', ASSUMPTION' : '') + ']').join('; '));
  process.exit(0);
}

// ---------- agent planner: node report.js --agent MODEL --box BOX --harness PROFILE [--recipe R.json] [--endpoint URL] [--proxy-url URL] [--subagents N] [--resume-note] [--live-window N] [--config CFG.json] [--json] ----------
// the harness layer above the serving recipe (src/agent.js; data/harnesses, data/agent-models.json, data/agent-lessons.json):
// a ready config (server argv, harness env/files, the derived window chain) and the pre-launch checks of the known seat
// failure classes. --config checks a given seat config instead of the planned one. Exit 0 = no FAIL, 1 = a FAIL, 2 = bad input
const agi = args.indexOf('--agent');
if (agi >= 0) {
  if (!fs.existsSync(path.join(__dirname, 'src', 'agent.js'))) { console.log('--agent: the harness layer (src/agent.js) is not in this copy'); process.exit(2); }
  const AG = require('./src/agent.js'), str = f => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : undefined; };
  const model = args[agi + 1], box = str('--box'), hid = str('--harness'), bad = m => { console.log('--agent: ' + m); process.exit(2); };
  const H = AG.loadHarnesses();
  if (H.errors.length) bad('harness profile errors: ' + H.errors.join('; '));
  const profile = H.profiles[hid];
  if (!profile) bad('--harness ' + hid + ': no profile (' + Object.keys(H.profiles).join(', ') + ')');
  const models = AG.loadModels(), lessons = AG.loadLessons(), mfacts = models[model] || {};
  // the recipe: --recipe, else the box+model recipe with a resident plan and the most MEASURED/FIT inputs
  let recipe = null, alts = [];
  if (str('--recipe')) recipe = JSON.parse(fs.readFileSync(str('--recipe'), 'utf8'));
  else {
    const dir = path.join(__dirname, 'recipes'), score = r => r.resident_plan ? 1000 + Object.values(r.resident_plan.inputs).filter(x => /MEASURED|FIT/.test(x.tag)).length : 0;
    alts = fs.readdirSync(dir).filter(f => f.endsWith('.json') && !f.endsWith('.check.json')).map(f => { try { return JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')); } catch (e) { return null; } })
      .filter(r => r && !Array.isArray(r) && r.model === model && r.box === box && r.conditions && r.conditions.engine_flags).sort((a, b) => score(b) - score(a));
    recipe = alts[0] || null;
  }
  if (!recipe) bad(`no recipe for model ${model} on box ${box} with conditions.engine_flags (give --recipe)`);
  const rates = AG.ratesOf(data, FM, recipe, mfacts), growth = AG.traceGrowth(data, (recipe.resident_plan || {}).trace);
  const serve = ((mfacts.serve || {})[box]) || {}, endpoint = str('--endpoint') || serve.endpoint || null;
  const P = AG.planAgent({ profile, recipe, mfacts, lessons, model, endpoint, max_subagents: Number(str('--subagents') || 0), resume_note: args.includes('--resume-note'), live_window: str('--live-window') ? Number(str('--live-window')) : undefined });
  const given = str('--config') ? JSON.parse(fs.readFileSync(str('--config'), 'utf8')) : null;
  const cfg = given ? given.config || given : P.cfg;
  const R = AG.checkAgent(cfg, { profile, mfacts, lessons, rates, growth, model, server: given ? AG.serverOf(recipe) : P.server });
  const vars = { provider: box + '-' + model, endpoint, api_key: 'none', model: serve.served_name || model, reasoning: !!FM.v(mfacts.reasoning), window: cfg.window, output_cap: cfg.output_cap,
    thinking_level: 'minimal', thinking_budget: cfg.thinking_budget ?? null, reserve: cfg.reserve ?? null, kept_tokens: FM.v((profile.compaction || {}).kept_tokens) ?? null,
    request_budget_field: cfg.request_budget ? 'thinking_budget_tokens' : null, proxy_url: str('--proxy-url') || '<seat proxy URL>', compact_pct: cfg.compact_pct ?? null,
    slot: P.server.slot, max_subagents: cfg.max_subagents ?? 0, summary_cap: cfg.summary_cap ?? null };
  const harness = profile.emit ? AG.emit(profile.emit, vars) : null, verdict = AG.verdictOf(R.checks);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify({ model, box, harness: hid, recipe: recipe.id, mode: given ? 'check given config' : 'plan', verdict, config: cfg, steps: given ? null : P.steps, server: given ? null : P.server, harness_config: given ? null : harness, rates, checks: R.checks, headroom: R.headroom }, null, 1) + '\n'); process.exit(R.checks.some(c => c.status === 'FAIL') ? 1 : 0); }
  console.log(`agent ${given ? 'config check' : 'plan'}: ${model} on ${box} through ${profile.label} [${profile.status} profile]`);
  console.log(`  recipe ${recipe.id}${alts.length > 1 ? ' (chosen over ' + alts.slice(1).map(r => r.id).join(', ') + ': resident plan with the most MEASURED/FIT inputs)' : ''}`);
  console.log('  rates: ' + rates.src);
  if (!given) {
    console.log('  derived (launch order):'); P.steps.forEach(s => console.log('    ' + s));
    console.log('  server argv' + (P.server.added.length ? ' (added by the plan: ' + P.server.added.join('; ') + ')' : '') + ':\n    ' + P.server.argv + (P.server.note ? '\n    (' + P.server.note + ')' : ''));
    if (harness && harness.env) { console.log('  harness env:'); Object.entries(harness.env).forEach(([k, x]) => console.log(`    ${k}=${x}`)); }
    if (harness && harness.files) Object.entries(harness.files).forEach(([f, x]) => console.log(`  ${f}:\n` + JSON.stringify(x, null, 1).split('\n').map(l => '    ' + l).join('\n')));
    if (harness && harness.command) console.log('  run: ' + harness.command);
    if (harness && harness.apply) console.log('  apply: ' + harness.apply);
    if (!harness) console.log('  harness config: none emitted (stub profile: ' + ['window', 'output_cap', 'compaction', 'thinking'].map(k => k + ' ' + (profile.config[k].key || 'UNKNOWN')).join('; ') + ')');
  } else console.log('  given config: ' + JSON.stringify(cfg));
  console.log('  checks:');
  R.checks.forEach(c => console.log(`    ${c.status.padEnd(7)} ${c.id.padEnd(19)} ${c.detail}\n            lesson ${c.lesson}: ${c.src.slice(0, 160)}${c.src.length > 160 ? '...' : ''}`));
  const note = R.checks.find(c => c.resume_note);
  if (note) console.log('  resume note to inject after each compaction summary:\n    ' + note.resume_note);
  console.log('verdict: ' + verdict);
  process.exit(R.checks.some(c => c.status === 'FAIL') ? 1 : 0);
}

// ---------- agent workload: per-turn replay, plus explicitly named legacy server-bound diagnostics ----------
// No RUN_ID selects the default curve config. all shows every config, including UNMODELLED ones.
const wki = args.indexOf('--workload');
if (wki >= 0) {
  const W = data.workload, num = f => { const i = args.indexOf(f); return i >= 0 ? Number(args[i + 1]) : undefined; }, str = f => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : undefined; };
  const opts = { profile: str('--profile'), fresh: num('--fresh'), prefill: num('--prefill'), n: str('--n') ? str('--n').split(',').map(Number) : undefined,
    trace: str('--trace'), server: str('--server'), decode_one: num('--decode-one'), warmup_s: num('--warmup-s'), window_s: num('--window-s'), gap_scale: num('--gap-scale'), stagger_scale: num('--stagger-scale') };
  const want = args[wki + 1] && !args[wki + 1].startsWith('--') ? args[wki + 1] : null;
  const t1 = x => x === null || x === undefined ? '?' : x === Infinity ? 'inf' : x.toFixed(1), pct = x => x === null || x === undefined ? '?' : (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %';
  const warn = v(W.settings.real_err_warn_pct) / 100;
  const turnRescore = FM.agentTurnRescore(data), printTurnRescore = () => {
    console.log('  POST-HOC rescore, not new prediction accuracy. Original frozen predictions remain unchanged');
    console.log('    entry: measured turns/agent-minute | frozen original | configured-input post-hoc (turns error, useful error) | held-out (turns error, useful error)');
    turnRescore.forEach(x => console.log(`    ${x.id}: ${t1(x.measured.turns)} | ${t1(x.before.turns)} (${pct(x.before.err_turns)}) | ${t1(x.after.turns)} (${pct(x.after.err_turns)}, ${pct(x.after.err_useful)}) | ${t1(x.held_out.turns)} (${pct(x.held_out.err_turns)}, ${pct(x.held_out.err_useful)})${x.held_out.bound ? ' conditional upper bound: unknown re-read' : ''}`));
    console.log('    Configured-input means each entry\'s declared mixture, not all measured inputs. Chunk rows retain advance predicted P, not the later measured P. Some rows reuse the scored run. Answer length and server prefix re-read are not predicted. GLM held-out turns miss by about -30%, distinct from its older frozen turn-count success');
  };
  if (want === 'all') {
    const all = FM.agentPlans(data, opts);
    if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(all.map(p => Object.assign({}, p, { cfg: p.cfg.id })), null, 1) + '\n'); process.exit(0); }
    console.log(`agent workload: ${all.length} curve configs. Primary: turns/agent-minute. Secondary: useful tok/s. POST-HOC inputs, not held-out validation`);
    all.forEach(p => console.log('  ' + p.rows.map(r => `n=${r.n} ${r.turn.status === 'MODEL' ? t1(r.turn.turns_per_agent_min) + ' turns/agent-minute, ' + t1(r.turn.useful_tps) + ' useful tok/s' + (r.turn.bound ? ' (conditional upper bound: unknown re-read)' : '') : 'UNMODELLED: ' + r.turn.why}${r.cpu_pool && r.cpu_pool.status === 'FAIL' ? ' WINDOW-FAIL' : ''}`).join('  ') + `  ${p.cfg.id}`));
    console.log('  Answer length uses measured or inferred model replay ratios, else recorded lengths. Server prefix re-read uses a prior, not a prediction. Use a config ID for sources');
    printTurnRescore();
    process.exit(0);
  }
  const C = data.curves, c = want ? C.configs.find(x => x.runs.indexOf(want) >= 0 || x.id === want) : C.configs.find(x => x.key === C.default);
  if (!c) { console.log('agent workload: ' + (want ? 'no curve config holds run ' + want : 'no default config') + ' (node report.js --curve all lists them)'); process.exit(want ? 2 : 0); }
  const P = FM.agentPlan(data, c, opts), RX = FM.replayChecks(data), RC = new Map(RX.map(x => [x.run, x.checks]));
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(Object.assign({}, P, { cfg: c.id, replay_checks: RX, turn_rescore: turnRescore }), null, 1) + '\n'); process.exit(0); }
  const pf = W.profiles[P.profile], cite = x => x.src.startsWith(x.tag) ? x.src : x.tag + ': ' + x.src;
  console.log(`agent workload: ${c.label}`);
  console.log(`  profile ${P.profile}: ${pf.label}; F = ${v(P.fresh)} fresh prompt tokens per output token (${cite(P.fresh)})`);
  ['delta_tokens', 'first_prompt_tokens', 'prompt_tokens', 'out_tokens'].filter(k => pf[k]).forEach(k => console.log(`    ${k}: ${Object.entries(v(pf[k])).map(([a, b]) => a + ' ' + b).join(', ')} (${pf[k].tag})`));
  console.log(`  P = ${P.prefill ? v(P.prefill) + ' prompt tok/s (' + cite(P.prefill) + ')' : 'UNKNOWN: no real-agent row of build ' + (P.evidence.key || '(none)') + (P.evidence.other.length ? ' (other builds: ' + [...new Set(P.evidence.other.map(x => x.build_key))].join(', ') + ', not borrowed)' : '') + '; give --prefill P'}`);
  console.log(`  D = decode capacity: ${P.fit_ok ? 'the fitted curve of this config (node report.js --curve ' + c.id + ')' : 'measured points only (' + P.why + ')'}; synthetic short-prompt runs measure D, never agent throughput${pf.prompt_tokens ? '; D is measured at the synthetic runs\' depth, and this profile\'s prompts run deeper (median ' + v(pf.prompt_tokens).median + ' tokens): decode at that depth is not separately measured' : ''}`);
  console.log('  Primary: turns/agent-minute. Secondary: useful tok/s from measured, inferred or recorded answer lengths, not predicted answer lengths');
  console.log('      n  turns/agent-minute  useful tok/s  out tokens/turn  solo time shares (decode / prefill / tool gap)');
  P.rows.forEach(r => {
    const t = r.turn;
    if (t.status !== 'MODEL') { console.log(`  ${r.n}: UNMODELLED: ${t.why}`); return; }
    console.log(`  ${String(r.n).padStart(5)} ${t1(t.turns_per_agent_min).padStart(18)} ${t1(t.useful_tps).padStart(13)} ${t1(t.out_per_turn).padStart(16)}  ${t.share ? [t.share.decode, t.share.prefill, t.share.gap].map(x => (100 * x).toFixed(1) + '%').join(' / ') : '?'}`);
    console.log(`        trace ${t.trace}, warm-up ${t.warmup_s} s, window ${t.window_s} s. Server ${t.server}: ${t.server_basis}${t.bound ? '. CONDITIONAL UPPER BOUND: unknown re-read assumed zero' : ''}`);
    console.log(`        ${t.calibration}. ${t.answer_length}. Prefix re-read: ${t.prefix_reread}`);
    t.inputs.forEach(x => console.log(`        [${x.tag}] ${x.name}: ${Array.isArray(x.v) ? JSON.stringify(x.v) : x.v}${x.basis ? ' (' + x.basis + ')' : ''}. ${x.src}${x.runs.length ? ' [runs: ' + x.runs.join(', ') + ']' : ''}`));
  });
  printTurnRescore();
  console.log(`  Legacy server-bound diagnostic WITHOUT tool gaps. Reads ${P.stall ? 'stall decode: 1 / (F / P + 1 / D)' : 'overlap decode: min(D, P / F)'}. These are not per-turn estimates`);
  console.log('      n       D   P / F  ceiling  legacy    binding  prefill busy  window rows');
  P.rows.forEach(r => {
    console.log(`  ${String(r.n).padStart(5)} ${t1(r.decode).padStart(7)}${r.decode_tag === 'FIT' && r.extrapolated ? 'x' : ' '}${t1(r.prefill_cap).padStart(7)} ${t1(r.ceiling).padStart(8)} ${t1(r.expect).padStart(9)}  ${(r.binding || '?').padEnd(7)}  ${r.busy === null ? '    ?' : (100 * r.busy).toFixed(0).padStart(4) + ' %'}        ${r.cpu_pool ? r.cpu_pool.status + ' (' + r.cpu_pool.pred.rows + ' rows, cap ' + r.cpu_pool.pred.cap + ')' : '-'}`);
    r.real.forEach(x => console.log(`        MEASURED ${x.tps} tok/s ${x.run}: own P ${t1(x.prefill)} F ${t1(x.fresh)} gives ${t1(x.own.expect)} expected (${pct(x.err_expect)}), ceiling ${t1(x.own.ceiling)} (${pct(x.err_ceiling)})${x.busy !== null ? ', prefill busy ' + (100 * x.busy).toFixed(1) + ' % (model ' + (x.own.busy === null ? '?' : (100 * x.own.busy).toFixed(1) + ' %') + ')' : ''}${x.err_expect !== null && Math.abs(x.err_expect) > warn ? '  MISS > ' + (100 * warn) + ' %' : ''}`));
    if (r.cpu_pool && r.cpu_pool.status !== 'PASS') console.log(`        window: ${r.cpu_pool.detail}`);
    r.real.forEach(x => (RC.get(x.run) || []).filter(c => c.status !== 'PASS').forEach(c => console.log(`        ${c.status} ${c.id} ${x.run}: ${c.detail}`)));
  });
  console.log('  (x = D extrapolated past the measured agent counts)');
  if (P.levers.length) console.log('  prefill levers (gains on P; a prefill-bound ceiling rises with them): ' + P.levers.map(l => `${l.id} [${l.tag}${l.inside_noise ? ', inside noise' : ''}]: x${l.gain.join('-')} -> P / F ${l.prefill_cap.map(t1).join('-')}`).join('; '));
  if (P.noise_pct !== null) console.log(`  replay noise: two identical real-agent replays differ by ~${P.noise_pct} % in agent tok/s (workload settings.replay_noise_pct); a single-pair difference below it is inside noise`);
  // every real-agent row of the ledger, any build: is its F a replay artifact, and was its window warm
  const flagged = RX.filter(x => x.checks[0].status === 'FLAG'), cold = RX.filter(x => x.checks[1].status !== 'PASS');
  console.log(`  replay checks on ${RX.length} real-agent rows: replay_artifact FLAGS ${flagged.length} (K = ${v(W.settings.replay_artifact_k)} x the reference), steady_state notes ${cold.length} cold-start windows`);
  RX.forEach(x => { const [a, s] = x.checks; console.log(`    ${a.status.padEnd(7)} ${x.run} n=${x.n}: ${a.excess === null ? '?' : a.excess.toFixed(1) + 'x'} (F ${a.fresh === null ? '?' : a.fresh} vs ${a.ref ? a.ref.v + ' ' + a.ref.basis + ' ' + a.ref.name : '?'})${a.surplus_tokens !== null ? ', ' + a.surplus_tokens + ' surplus fresh tokens' : ''}; steady_state ${s.status}${s.warmup_s !== null ? ' (warmup_s ' + s.warmup_s + ')' : ''}`); });
  if (flagged.length) console.log('    suspected causes: ' + v(W.settings.replay_artifact_causes).join('; '));
  if (cold.length) console.log('    cold-start window, F upper bound: a row with no warm-up times every agent\'s cold first prompt (record the replay with warmup_s)');
  process.exit(0);
}

// ---------- serving priors: node report.js --priors [recipe.json] [--json] ----------
// data.priors (data/priors-serving.json): every prior, or the ones whose applies_when a recipe's facts satisfy
const pri = args.indexOf('--priors');
if (pri >= 0) {
  const file = args[pri + 1] && !args[pri + 1].startsWith('--') ? args[pri + 1] : null;
  let r = null;
  if (file) { try { r = JSON.parse(fs.readFileSync(file, 'utf8')); } catch (e) { console.error('cannot read recipe ' + file + ': ' + e.message); process.exit(2); } }
  const rows = r ? FM.priorsFor(data, r) : data.priors.rows;
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(r ? { recipe: r.id, facts: FM.priorFacts(data, r), priors: rows } : rows, null, 1) + '\n'); process.exit(0); }
  console.log(`serving priors: ${rows.length} of ${data.priors.rows.length}` + (r ? ` apply to ${r.id} (${JSON.stringify(FM.priorFacts(data, r))})` : ' (give a recipe to list the ones that apply)'));
  rows.forEach(p => console.log(`  ${p.id} [${p.tag}, ${p.evidence}]: ${FM.fmtPrior(p)}\n    ${p.statement}\n    applies when ${JSON.stringify(p.applies_when)}; ${p.src}`));
  process.exit(0);
}

// ---------- batched decode: node report.js --batch [--json] ----------
// N concurrent streams of one model (data.batch): the fit of the free constants per miss mode, its residuals on the ledger rows,
// the hit-rate sensitivity, the one-card vs split twin, and the planning table (config x kernel variant x context x streams)
// Per-phase roofline (data.roofline, src/model.js phaseBound): node report.js --roofline [--json] prints the worked checks
// (predicted vs measured, the binding term at the bound and at the fitted eta) and the batch landscapes; with --box B --model M
// --engine E [--store S] [--tokens T] [--depth D] [--chunk C] [--ctx X] [--unlock stock|unlocked] [--draft] [--fresh F]
// [--placement cpu_only --threads N --expert-quant q2_K,q3_K] it bounds one
// query: prefill and decode at batch 1 and N, then the landscape B = 1 ... 128 with the agent prefill/decode mix
// Variants registry (data/variants.json, src/model.js variantReport): node report.js --variants [--family F] [--json]
// every variant of a model (quant, expert prune, fine-tune, re-quant) with its measured fidelity / screen / best speed or UNMEASURED,
// and, where the multibox model prices the family, the PREDICTED decode tok/s at one stream on each layout of settings.layouts
// (the same pipelinePlan / pipelineRoof as --multibox). settings.whatif_bases adds untried prunes (settings.whatif_prunes).
// Quality is never predicted: a pruned or requantized copy needs a screen first.
// time per task (src/model.js taskRank, data/task-profiles.json): node report.js --task [WORKLOAD] [--sample S] [--json]. Each sample
// of the workload ranks the serving entries by card-seconds a passing task (turns a task x (prefill + output tokens x seconds a
// token + tool seconds) / the pass rate / lanes), with passes and tasks an hour per card, the entry's tok/s and its rank by tok/s
// beside, the speed's tag (MEASURED / SCALED / INHERITED), an edit's spec, the terms the sample leaves out, the entries with no
// agent-loop measurement in tok/s order (TOK_S_ONLY, never ranked with the others), the UNKNOWN rows with why, and the sample's
// checks against what its record measured
const tki = args.indexOf('--task');
if (tki >= 0) {
  const want = args[tki + 1] && !args[tki + 1].startsWith('--') ? args[tki + 1] : null, si = args.indexOf('--sample');
  const R = FM.taskRank(data, want, si >= 0 ? args[si + 1] : null);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(R, null, 1) + '\n'); process.exit(R.status === 'OK' ? 0 : 2); }
  if (R.status !== 'OK') { console.log('--task: ' + R.why); process.exit(2); }
  const f0 = x => x === null || x === undefined ? '-' : x >= 100 ? x.toFixed(0) : x.toFixed(1), pc = x => x === null || x === undefined ? '-' : (100 * x).toFixed(0) + ' %';
  console.log('time per task: ' + R.workload + ' = ' + R.label + (R.agentic ? ' (agentic: turns a task x (a model turn + tool wait))' : ' (one turn a task)'));
  console.log('a passing task: ' + R.pass.about);
  R.samples.forEach(s => {
    console.log('\nsample ' + s.id + ': ' + s.label + '\n  ' + s.stat + '\n  thinking: ' + s.thinking + '\n  ranked by ' + s.rank_by + (s.unmodelled.length ? '; left out for every row: ' + s.unmodelled.join('; ') : ''));
    console.log('  rank  ' + (s.terms.pass ? 'card s/pass' : 'card s/task') + '  passes/hr/card  pass  lane s/task = turns x (turn s (prefill + decode) + tool s)   tok/s (rank by tok/s)  speed      entry');
    s.ranked.forEach(r => {
      console.log('  ' + String(r.rank).padStart(4) + '  ' + f0(r.rank_s).padStart(11) + '  ' + f0(r.passes_per_hr_card).padStart(14) + '  ' + pc(r.pass_rate).padStart(4) + '  ' +
        (f0(r.task_s) + ' = ' + f0(r.turns) + ' x (' + f0(r.turn_s) + ' (' + (r.prefill_s === null ? 'inside' : f0(r.prefill_s)) + ' + ' + f0(r.decode_s) + ') + ' + f0(r.tool_s_per_turn) + ')').padEnd(57) +
        (f0(r.speed.tok_s) + ' (' + r.rank_by_tok_s + ')').padStart(21) + '  ' + r.speed.tag.padEnd(9) + '  ' + r.entry + ' [' + r.lanes + ' lanes]');
      console.log('        ' + r.label + '; ' + r.subject + ': ' + f0(r.out_per_turn) + ' tokens a turn' + (r.think_per_turn ? ' + ' + f0(r.think_per_turn) + ' thinking' : '') + (r.prompt_per_turn ? ', prompt ' + f0(r.prompt_per_turn) : '') +
        '; ' + (r.speed.streamed ? 'prefill ' + f0(r.speed.lane_prefill_tps) + ' fresh tok/s a lane at ' + (100 * r.speed.cached_share).toFixed(1) + ' % cached, ' : 'prefill inside the rate, ') + (1e3 * r.speed.s_per_token).toFixed(1) + ' ms a token a lane' +
        (r.speed.inherited_from ? '; speed INHERITED from ' + r.speed.inherited_from : '') + (r.speed.scaled ? '; speed ' + r.speed.scaled.from + ' x ' + r.speed.scaled.ratio + ' (measured ratio)' : '') +
        (r.strict_rate !== null ? '; strict ' + pc(r.strict_rate) : '') + '; card s a task attempt ' + f0(r.card_s) + ', ' + f0(r.tasks_per_hr_card) + ' an hour; quality ' + (r.quality.status === 'MEASURED' ? r.quality.verdict : r.quality.status));
      if (r.edit) console.log('        edit: ' + r.edit.kind + ' ' + (r.edit.variant || '') + (r.edit.spec && r.edit.spec.adapter ? ' = ' + r.edit.spec.adapter + ' rank ' + r.edit.spec.rank + ' alpha ' + r.edit.spec.alpha + ', ' + r.edit.spec.apply + '; layers ' + r.edit.spec.layers + '; quant ' + r.edit.spec.quant : r.edit.what ? ': ' + r.edit.what : ''));
      if (r.reference) console.log('        measured: ' + Object.entries(r.reference).map(([k, x]) => k + ' ' + x.v).join(', '));
    });
    if (s.fallback.length) console.log('  ' + R.fallback_label + ' (no agent-loop measurement in this sample, so ordered by tok/s alone, never ranked with the rows above):\n' +
      s.fallback.map(r => '    ' + String(r.fallback_rank).padStart(2) + '  ' + f0(r.speed.tok_s).padStart(6) + ' tok/s ' + r.speed.tag.padEnd(9) + ' ' + r.entry + ' (' + r.subject + ')').join('\n'));
    if (s.unknown.length) console.log('  not ranked (UNKNOWN):\n' + s.unknown.map(r => '    ' + r.entry + ': ' + r.why).join('\n'));
    s.checks.forEach(c => console.log('  check ' + c.entry + ' ' + c.metric + ': predicted ' + f0(c.predicted) + ', record ' + f0(c.read) + ', band [' + c.band.join(', ') + ']: ' + c.status));
  });
  console.log('\nSpeeds: MEASURED = a loaded lane run or an agent loop at its own lanes; SCALED = a base entry\'s measured speed x a ratio both arms measured on one rig; INHERITED = an edited entry\'s base speed until its own is measured. ' + R.fallback_label + ' rows have no turns measured for their model in the sample.');
  process.exit(0);
}
if (args.includes('--variants')) {
  const want = (() => { const i = args.indexOf('--family'); return i >= 0 ? args[i + 1] : null; })();
  const R = FM.variantReport(data);
  R.families = R.families.filter(f => !want || f.family === want);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(R, null, 1) + '\n'); process.exit(0); }
  const gb = (b, d) => b === null || b === undefined ? 'bytes not recorded' : (d ? '~' : '') + (b / 1e9).toFixed(1) + ' GB' + (d ? ' (derived)' : '');
  const rd = r => {
    const fi = r.fidelity, f = fi.status === 'MEASURED' ? 'KL ' + fi.kl_generated + (fi.arg_values_earf !== null ? ', arg EARf ' + fi.arg_values_earf : '') : 'UNMEASURED';
    return 'fidelity ' + f + '; screen ' + (r.screen.status === 'MEASURED' ? r.screen.verdict : 'UNMEASURED') + '; best speed ' + (r.speed.status === 'MEASURED' ? r.speed.tok_s + ' tok/s (' + r.speed.box + ')' : 'UNMEASURED');
  };
  R.families.forEach(f => {
    console.log('\n' + f.name + ' (' + f.family + ')');
    f.rows.forEach(x => {
      console.log('  ' + x.id + ' [' + x.kind + (x.whatif ? ', what-if' : '') + '] ' + x.label + ', ' + gb(x.total_bytes, x.bytes_derived));
      console.log('      ' + rd(x.readings));
      const p = x.predicted.map(y => y.label + ': ' + (y.status === 'PREDICTED' ? 'PREDICTED ' + y.tok_s.toFixed(1) + ' tok/s' : y.status + (y.status === 'DOES NOT FIT' || y.status === 'NOT PRICED' ? ' (' + y.why.slice(0, 80) + ')' : '')));
      if (x.predicted.length && x.predicted.every(y => y.status === 'NOT PRICED')) console.log('      speed: NOT PRICED (' + x.predicted[0].why + ')');
      else p.forEach(l => console.log('      ' + l));
    });
  });
  console.log('\n' + R.engine_line + '\n' + R.quality_line);
  process.exit(0);
}
// Multi-box serving plans (data/multibox.json candidates, src/model.js pipelineLandscape): node report.js --multibox [--id ID] [--json]
// each candidate's layer split per card (refused when a stage passes its card or a hop has no measured round trip), decode at
// every B (serial llama.cpp RPC and the ring arm), the hop share, the stream capacity at the plan's depth, prefill, and the
// agent duty-cycle useful tok/s by B. Plans are ranked by the replica gate (src/model.js replicaGate), never by raw tok/s:
// each prints its aggregate beside the replica baseline (its cards run apart, the best single-card recipe at the same or
// higher coding rung each) and GAINS / CAPACITY-ONLY / CAPACITY-REQUIRED; then every measured split (card_curves anchors,
// data.curves configs) gets the same verdict on measured numbers
if (args.includes('--multibox')) {
  const want = (() => { const i = args.indexOf('--id'); return i >= 0 ? args[i + 1] : null; })();
  const out = FM.replicaRank((data.multibox.candidates || []).filter(c => !want || c.id === want).map(c => Object.assign({ id: c.id, label: c.label }, FM.pipelineLandscape(data, c))), L => L.replica);
  const measured = want ? [] : FM.replicaMeasured(data);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify({ candidates: out, measured }, (k, x) => (k === 'g' || k === 'line' ? undefined : x), 1) + '\n'); process.exit(0); }
  const f1 = x => x === null || x === undefined ? '-' : x >= 100 ? x.toFixed(0) : x.toFixed(1), pc = x => x === null || x === undefined ? '-' : (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %';
  // one gate line: the split at N x a agents, the replicas at a a card, the gain, the verdict and what it rests on
  const gateLine = (R, pre) => {
    if (!R) return pre + 'replica gate: -';
    if (!R.rows) return pre + 'replica gate: ' + R.verdict + (R.why ? ' (' + R.why + ')' : '');
    const lines = [pre + 'replica gate: ' + R.verdict + (R.partial ? ' (over a partial baseline)' : '') + (R.uncalibrated ? ' (UNCALIBRATED point)' : '') + ': split ' + f1(R.split_tps) + ' tok/s at ' + R.agents + ' agents (B ' + R.split_B + ') vs replicas ' + f1(R.replica_tps) + ' (' + R.a + ' a card), gain ' + pc(R.gain) + ', margin ' + (100 * R.margin).toFixed(0) + ' % (' + R.margin_basis + '), rung >= ' + R.floor + (R.earf !== null && R.earf !== undefined ? ', split EARf ' + R.earf : '')];
    const top = R.rows[R.rows.length - 1];
    lines.push(pre + '  replicas at ' + R.a + ' a card: ' + top.cards.map(c => c.box + ' ' + c.gpu + ' ' + (c.recipe ? c.recipe + ' [' + c.tag + (c.memory !== 'vram' ? ', ' + c.memory : '') + (c.earf !== null && c.earf !== undefined ? ', EARf ' + c.earf : '') + '] ' + f1(c.tps) + ' at b ' + c.b : 'none at the rung (unpriced)') + (c.capped ? ' (DRAM cap)' : '')).join('; '));
    lines.push(pre + '  by a (agents a card: split / replicas): ' + R.rows.map(r => r.a + ': ' + f1(r.split_tps) + ' / ' + f1(r.replica_tps)).join(', '));
    if (R.alternate) lines.push(pre + '  ' + (R.alternate.dram_per_box === 1 ? 'one DRAM replica a box (' + R.dram_shared.join(', ') + ' share their DRAM; never measured two at once): ' : 'DRAM cap lifted: ') + R.alternate.verdict + ', replicas ' + f1(R.alternate.replica_tps) + ', gain ' + pc(R.alternate.gain));
    if (R.fidelity_matched) lines.push(pre + '  replicas at the split\'s tool-argument fidelity or better (arg_values EARf >= ' + R.fidelity_matched.earf_min + '; below it: ' + R.fidelity_matched.below.join(', ') + '): ' + R.fidelity_matched.verdict + ', replicas ' + f1(R.fidelity_matched.replica_tps) + ', gain ' + pc(R.fidelity_matched.gain));
    return lines.join('\n');
  };
  console.log('ranked by the replica gate (GAINS by gain, CAPACITY-REQUIRED, CAPACITY-ONLY by gain; never by raw tok/s); aggregate decode on both sides');
  out.forEach((L, i) => {
    console.log('\n#' + (i + 1) + ' ' + L.id + ': ' + L.label);
    if (L.status !== 'OK') { console.log('  ' + L.status + ': ' + L.why); return; }
    console.log(gateLine(L.replica, '  ') + '\n  (best useful ' + (L.best_useful ? f1(L.best_useful.useful_tps) + ' tok/s at B ' + L.best_useful.B : '-') + '; a measured replica ran at its own bench depth, the split is priced at depth ' + L.plan.ctx + ')');
    const p = L.plan;
    console.log('  weights ' + p.weights_gb.toFixed(1) + ' GB on ' + p.vram_gb.toFixed(1) + ' GB free VRAM; a stream at depth ' + p.ctx + ' holds ' + p.stream_gb.toFixed(2) + ' GB; capacity ' + p.capacity_streams + ' streams; prefill ' + f1(L.prefill.tps) + ' tok/s (2,048 tokens)');
    p.stages.forEach(s => console.log('  stage ' + (s.box + ' ' + s.gpu).padEnd(16) + String(s.layers).padStart(3) + ' layers ' + s.weights_gb.toFixed(1).padStart(5) + ' GB, room ' + s.room_gb.toFixed(1).padStart(5) + ' GB, ' + s.line.backend + ' ' + s.line.rate_gbs.toFixed(0) + ' GB/s ' + s.line.tag));
    L.rows.forEach(r => console.log('  B ' + String(r.B).padStart(3) + '  per stream ' + f1(r.per_stream_tps).padStart(5) + '  aggregate ' + f1(r.aggregate_tps).padStart(5) + '  ring ' + f1(r.ring_aggregate_tps).padStart(5) + '  hops ' + (100 * r.hop_share).toFixed(1) + ' %  slowest ' + r.slowest + (r.fits ? '' : '  PAST CAPACITY') + (r.calibration === 'UNCALIBRATED' ? '  UNCALIBRATED (' + r.uncalibrated.join('; ') + ')' : '')));
    if (L.uncalibrated_from_B) console.log('  UNCALIBRATED from B ' + L.uncalibrated_from_B + ': those rows price a class with no batch-curve constant at its bandwidth line; no phase_bound claim there');
    if (L.agents && L.agents.status === 'OK') console.log('  agents (useful tok/s by B, B_eff): ' + L.agents.rows.filter(r => r.status === 'OK').map(r => r.B + ': ' + f1(r.useful_tps) + ' (' + r.b_eff.toFixed(1) + ')').join(', '));
    console.log('  best useful: ' + (L.best_useful ? f1(L.best_useful.useful_tps) + ' tok/s at B ' + L.best_useful.B + ' (' + f1(L.best_useful.per_agent) + ' an agent)' : '-'));
  });
  if (measured.length) {
    const A = measured.filter(m => m.source === 'card_curves anchor'), C = measured.filter(m => m.source !== 'card_curves anchor');
    console.log('\nmeasured splits (card_curves anchors) vs their replicas, ranked by the gate:');
    FM.replicaRank(A, m => m).forEach(m => console.log('\n  ' + m.id + ' (' + m.cards.join(' + ') + ', ' + m.model + ')\n' + gateLine(m, '    ')));
    if (C.length) {
      const n = {}; C.forEach(m => { n[m.verdict] = (n[m.verdict] || 0) + 1; });
      const R = FM.replicaRank(C, m => m);
      console.log('\nmeasured in-box splits (data.curves configs with one stage a card): ' + C.length + ' configs, ' + Object.entries(n).map(([k, x]) => x + ' ' + k).join(', '));
      [R[0], R[R.length - 1]].forEach((m, i) => console.log('\n  ' + (i ? 'last: ' : 'first: ') + m.id + ' (' + m.cards.join(' + ') + ')\n' + gateLine(m, '    ')));
    }
  }
  return; // Let Node drain the whole text report when stdout is a pipe.
}
// The per-card batch curves (data/multibox.json card_curves, src/model.js cardCurveRescore / agentPointRescore): node report.js
// --cardcurve [--json]: the constants and the calibration point each is solved from, then every measured multi-box point
// predicted (calibration vs hold-out marked, the old bandwidth line beside it), then the R8 agent points under the served-engine sim
if (args.includes('--cardcurve')) {
  const R = FM.cardCurveRescore(data), A = FM.agentPointRescore(data);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify({ pipeline: R, agents: A }, null, 1) + '\n'); process.exit(0); }
  const f1 = x => x === null || x === undefined ? '-' : x >= 100 ? x.toFixed(0) : x.toFixed(1), pc = x => x === null || x === undefined ? '-' : (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %';
  if (R.status !== 'OK') { console.log(R.why); process.exit(1); }
  console.log('constants (each solved from ONE calibration point, in order):');
  R.constants.forEach(c => console.log('  ' + c.constant.padEnd(24) + ' ' + (c.value === undefined ? '-' : c.value.toFixed(4)).padStart(9) + ' ' + (c.unit || '') + '  <- ' + c.anchor + ' B ' + c.B + ' (' + c.measured_tps + ' tok/s) ' + (c.status === 'SOLVED' ? '' : c.status)));
  console.log('\nmulti-box points (llama.cpp; aggregate tok/s): use, measured, predicted, err, bandwidth line, err, curve');
  R.rows.forEach(r => console.log('  ' + (r.anchor + ' B ' + r.B).padEnd(22) + ' ' + r.use.padEnd(10) + ' ' + f1(r.measured).padStart(6) + ' ' + (r.status === 'REFUSED' ? 'REFUSED ' + r.why : f1(r.predicted).padStart(6) + ' ' + pc(r.err).padStart(9) + '   ' + f1(r.line_tps).padStart(6) + ' ' + pc(r.line_err).padStart(9) + '  ' + r.calibration + (r.note ? '  (' + r.note + ')' : ''))));
  const S = x => 'n ' + x.n + ', median |err| ' + (x.median_abs_pct === null ? '-' : x.median_abs_pct.toFixed(1) + ' %') + ', median err ' + (x.bias_pct === null ? '-' : x.bias_pct.toFixed(1) + ' %') + ', within 25 % ' + x.within_25;
  console.log('  hold-out: ' + S(R.holdout) + '; B 1: ' + S(R.holdout_b1) + '; B > 1: ' + S(R.holdout_batched) + (R.uncalibrated.length ? '; UNCALIBRATED (left out): ' + R.uncalibrated.join(', ') : ''));
  if (A.status === 'OK') {
    console.log('\nagent points (useful tok/s; served-engine sim): measured, evict branch (err), today no refit (err), step-increment arm (err, use), B_eff / stall % / read busy % predicted vs measured, turns per agent-minute (step-increment arm vs measured), batch-mode step term charged');
    A.rows.forEach(r => console.log('  ' + r.label.padEnd(24) + ' ' + (r.status !== 'OK' ? r.why : f1(r.measured.useful_tps).padStart(6) + '  ' + f1(r.evict_branch_useful).padStart(5) + ' ' + pc(r.evict_branch_err).padStart(9) + '  ' + f1(r.predicted.useful_tps).padStart(6) + ' ' + pc(r.err).padStart(9) +
      (r.scaled ? '  ' + f1(r.scaled.useful_tps).padStart(6) + ' ' + pc(r.scaled.err).padStart(9) + ' ' + r.scaled.use.padEnd(10) : '') + '  B_eff ' + f1(r.predicted.b_eff) + ' / ' + f1(r.measured.b_eff) + '  stall ' + f1(r.predicted.stall_pct) + ' / ' + f1(r.measured.stall_pct) + '  busy ' + f1(r.predicted.read_busy_pct) + ' / ' + f1(r.measured.prefill_busy_pct) +
      (r.measured.turns_per_agent_min !== undefined && r.scaled ? '  turns ' + r.scaled.turns_per_agent_min.toFixed(2) + ' / ' + r.measured.turns_per_agent_min + ' (' + pc(r.scaled.turns_err) + ')' : '') + (r.batch_mode && r.batch_mode.applied ? '  batch mode x ' + FM.v(r.batch_mode.term).toFixed(3) : '')) + (r.count === 'VERIFIED' ? '' : '  UNVERIFIED-COUNT')));
    Object.entries(A.sets).forEach(([k, S]) => console.log('  set ' + k + ': ' + S.n + ' points, step-increment arm hold-out median |err| ' + f1(S.holdout_median_abs_pct) + ' % (n ' + S.holdout_n + '); calibrates: ' + S.calibrates.join(', ')));
    console.log('  median |err|: evict branch ' + f1(A.evict_branch_median_abs_pct) + ' % (n ' + A.evict_branch_n + '), today no refit ' + f1(A.median_abs_pct) + ' %' + (A.decode_step_increment ? ', step-increment arm on the hold-outs ' + f1(A.scaled_holdout_median_abs_pct) + ' % (n ' + A.scaled_holdout_n + '; lambda ' + A.decode_step_increment.v.toFixed(3) + (A.decode_step_increment.count === 'VERIFIED' ? '' : ' UNVERIFIED-COUNT') + ', calibration residual ' + pc(A.decode_step_increment.cal_residual) + ', ' + A.decode_step_increment.src + ')' : ''));
    if (A.unverified_count.length) console.log('  UNVERIFIED-COUNT (measured.turn_counted_if is not ' + A.count_rule + '): ' + A.unverified_count.join(', '));
  }
  process.exit(0);
}
// SCOPE, from the window-8 hold-out: LOCAL PLACEMENT ONLY. The calculator has no term for serving experts from another
// card, and on window 8's three remote-expert arms it was 157% to 519% out (R2: 48.1 measured against 298.2 predicted).
// Do not use it on any arm that moves experts off the cards.
// WHAT THIS CALCULATOR DOES AND DOES NOT CLAIM. It prices PLACEMENT - which card holds which layers, experts and state -
// for a workload whose row mix and idle share are GIVEN. It does NOT predict what an engine setting does to the mix: a
// PREFILL_ROWS or MAX_TOKENS change moves the prompt and decode row rates, and this model has no term for that. So a
// plan's rate is a rate AT THE MIX IT WAS GIVEN, and comparing two plans is only meaningful at the same mix. The
// steady-decode check below is the honest test of the cost model: each arm is fed its OWN measured prompt load and idle
// share, and the model must reproduce its measured steady decode rate. A miss there points at the cost model, not at a
// missing settings term.
// The XeStrata engine's plans (data/multibox.json xestrata, src/model.js xePlans / xeRescore): node report.js --xestrata
// [--json] [--whatif SCALE] [--slots 16,32]. Each plan prints its total tok/s and tok/s a stream at every slot count, the
// largest context that fits with everything in VRAM, and which stage sets the pace; then the measured pool points scored
// against the plan they ran on (one calibration, the rest hold-outs). --whatif scales the remote card's window time
// (1.0 = today, lower = after a kernel port), so the same table shows what a port buys
if (args.includes('--xestrata')) {
  const str = f => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : undefined; };
  const wi = str('--whatif'), slots = str('--slots') ? str('--slots').split(',').map(Number) : [16, 32];
  const whatif = wi !== undefined ? { remote_window_scale: Number(wi) } : undefined;
  const plans = FM.xePlans(data, { slots, whatif }), R = FM.xeRescore(data);
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify({ plans, rescore: R }, null, 1) + '\n'); process.exit(0); }
  const f1 = x => x === null || x === undefined ? '-' : x >= 100 ? x.toFixed(0) : x.toFixed(1), pc = x => x === null || x === undefined ? '-' : (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %';
  console.log('XeStrata plans (window pipeline; the measured B70 table, a remote card at its measured whole-window ratio' + (whatif ? ', the what-if remote window scale ' + whatif.remote_window_scale : '') + ')');
  console.log('  ' + 'plan'.padEnd(18) + slots.map(s => ('  ' + s + ' slots: tok/s, a stream, ctx').padEnd(30)).join('') + '  pace');
  plans.forEach(p => {
    if (p.status !== 'OK') { console.log('  ' + p.id.padEnd(18) + ' ' + p.status + ': ' + p.why); return; }
    console.log('  ' + p.id.padEnd(18) + slots.map(s => { const a = p.at[s], f = p.frontier[s]; return ('  ' + f1(a.server_tps).padStart(5) + ', ' + f1(a.per_stream_tps).padStart(5) + ', ' + String(f.ctx).padStart(6) + (f.tag === 'FORECAST' ? '*' : ' ')).padEnd(30); }).join('') + '  ' + p.at[slots[0]].pace);
  });
  console.log('  * the context is FORECAST (the xs_kv_plan law with the plan\'s own session budget); an unstarred one is the measured frontier');
  // the function rows: which bytes are worth moving across the network, and which the records cannot size
  const F0 = plans.find(p => p.status === 'OK' && p.functions);
  if (F0) {
    console.log('\nfunction budget (window 5 run t1, 16 x 131,072): where it runs, its bytes, its time share, the candidate');
    console.log('  ' + 'function'.padEnd(22) + 'where'.padEnd(26) + 'bytes GiB'.padStart(10) + 'time %'.padStart(8) + '  candidate');
    F0.functions.forEach(f => console.log('  ' + f.id.padEnd(22) + String(f.where).padEnd(26) + (f.bytes_gib === null ? 'UNKNOWN' : f.bytes_gib.toFixed(2)).padStart(10) + (f.time_share_pct === null ? '-' : f.time_share_pct.toFixed(1)).padStart(8) + '  ' + f.candidate));
  }
  if (R.status === 'OK') {
    console.log('\npool points (server tok/s; the plan they ran on): use, measured, predicted, err, rows a second, pace');
    R.rows.forEach(r => console.log('  ' + r.id.padEnd(10) + ' ' + r.use.padEnd(10) + ' ' + f1(r.measured).padStart(6) + ' ' + f1(r.predicted).padStart(6) + ' ' + pc(r.err).padStart(9) + '  ' + f1(r.rows_per_s).padStart(6) + '  ' + r.pace));
    console.log('  hold-out: n ' + R.holdout.n + ', median |err| ' + (R.holdout.median_abs_pct === null ? '-' : R.holdout.median_abs_pct.toFixed(1) + ' %') + ', median err ' + (R.holdout.bias_pct === null ? '-' : R.holdout.bias_pct.toFixed(1) + ' %') + '; efficiency ' + R.efficiency.v.toFixed(4) + ' (' + R.efficiency.src + ')');
    // the steady-decode check: each arm fed its OWN measured mix. This is the honest test of the cost model, because the
    // mix is an input - a miss points at the cost model, not at a settings term the model does not have.
    if (R.steady && R.steady.n) {
      console.log('\nsteady decode (each arm fed its own measured prompt load and idle share; the model must reproduce its rate)');
      R.rows.filter(r => r.steady).forEach(r => console.log('  ' + r.id.padEnd(10) + ' measured ' + f1(r.steady.measured).padStart(6) + ' predicted ' + (r.steady.predicted === null ? '-' : f1(r.steady.predicted)).padStart(6) + ' err ' + (r.steady.err === null ? '-' : pc(r.steady.err)).padStart(7) + '  | prompt rows/s ' + f1(r.steady.prompt_rows_s).padStart(6) + '  idle ' + (100 * r.steady.idle).toFixed(1) + ' %  rows a window ' + f1(r.steady.rows_a_window)));
      console.log('  steady decode: n ' + R.steady.n + ', median |err| ' + (R.steady.median_abs_pct === null ? '-' : R.steady.median_abs_pct.toFixed(1) + ' %') + ', median err ' + (R.steady.bias_pct === null ? '-' : (R.steady.bias_pct >= 0 ? '+' : '') + R.steady.bias_pct.toFixed(1) + ' %'));
    }
  } else console.log('\npool points: ' + R.why);
  process.exit(0);
}
const rfi = args.indexOf('--roofline');
if (rfi >= 0) {
  const str = f => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : undefined; }, num = f => str(f) !== undefined ? Number(str(f)) : undefined;
  const f1 = x => x === null || x === undefined ? '-' : x >= 100 ? x.toFixed(0) : x.toFixed(1), pc = x => x === null || x === undefined ? '-' : (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %';
  const landRows = L => L.rows.map(x => x.status !== 'OK' ? '  B ' + x.B + ': ' + x.why : '  B ' + String(x.B).padStart(3) + '  per stream ' + f1(x.per_stream_tps).padStart(5) + '  aggregate ' + f1(x.aggregate_tps).padStart(5) +
    '  distinct experts/layer ' + x.distinct_experts_per_layer.toFixed(0).padStart(3) + '  rows/expert ' + x.rows_per_expert.toFixed(2).padStart(5) + '  weight GB/out tok ' + x.weight_gb_per_output_token.toFixed(3) + '  KV+state GB/step ' + x.kv_state_gb_per_step.toFixed(2) +
    (x.fits_vram ? '' : '  PAST VRAM CAPACITY') + '  compute ' + (100 * x.compute_share).toFixed(1) + ' %  binds: ' + x.binding + (x.useful_tps !== null ? '  | agent mix useful ' + f1(x.useful_tps) + ' (' + f1(x.useful_per_agent) + ' each), binds: ' + x.mix_binding : ''));
  const landHead = L => 'landscape: F ' + (L.F === null ? '-' : L.F) + ' fresh prompt tokens an output token, prefill ' + f1(L.prefill_tps) + ' tok/s' + (L.prefill_eta ? ' (eta ' + L.prefill_eta.toFixed(3) + ')' : ' (bound, no fit)') +
    ', decode efficiency ' + (L.decode_eta ? L.decode_eta.toFixed(3) + ' FIT' : 'none (bound): ' + L.decode_why) + ', VRAM holds ' + (L.capacity_streams === null ? '-' : L.capacity_streams) + ' streams at ctx ' + L.query.ctx +
    ', compute overtakes bandwidth at B = ' + (L.compute_overtakes_bandwidth_at || 'none up to 128') +
    '\n  binding changes: ' + (L.binding_changes.length ? L.binding_changes.map(c => 'B ' + c.B + ' ' + c.from + ' -> ' + c.to).join('; ') : 'none') +
    '; best useful ' + (L.best_useful ? f1(L.best_useful.useful_tps) + ' at B = ' + L.best_useful.B + ' inside the VRAM capacity' : '-') +
    (L.best_useful_any && L.best_useful && L.best_useful_any.B !== L.best_useful.B ? ' (' + f1(L.best_useful_any.useful_tps) + ' at B = ' + L.best_useful_any.B + ' past it)' : '') +
    '\n  prefill GEMMs by rows: ' + (L.prefill_shapes.join('; ') || '-') + '\n  decode experts at B 1: ' + ((L.rows[0] || {}).experts_shape || '-');
  const explainLines = ex => ex.status !== 'OK' ? ['explain: ' + ex.why] : ['explain (' + ex.agents + ' agent(s); the agent mix binds ' + ex.mix_binds + '): prefill binds ' + ex.prefill.binding + ', next ' + ex.prefill.next + '; decode binds ' + ex.decode.binding + ', next ' + ex.decode.next + '; ' + (ex.relief ? (ex.relief.relieves_binding ? 'relieve ' + ex.target + ' with ' : 'nothing in the search relieves ' + ex.target + '; best other: ') + ex.relief.id + ' ' + pc(ex.relief.gain) : 'no rearrangement in the search gains'),
    '  base: useful ' + f1(ex.search.base.useful_tps) + ' tok/s = 1 / (1 / decode ' + f1(ex.search.base.decode_agg) + ' + F ' + ex.search.fresh + ' / prefill ' + f1(ex.search.base.prefill_tps) + '); ' + ex.search.base.arithmetic]
    .concat(ex.search.rows.map(r => '  ' + (r.status !== 'OK' ? r.id + ': ' + r.why : (pc(r.gain).padStart(8) + '  ' + r.change + ' [relieves ' + r.targets + ']' + (r.needs_code ? ' NEEDS CODE: ' + r.needs_code : '') + (r.condition ? ' if: ' + r.condition : '') + '\n            ' + r.arithmetic))));
  // --predict SPEC.json: write the prediction record BEFORE the run (data/predictions-roofline-ID.json with the time and the RM
  // commit; refuses a spec with no hypothesis, tested term or band, and an id that already has a record). --score ID --measured X --measured-utc T: score a run
  // against its record (refuses a run measured before its record, and a time with no zone), with the term attribution from the
  // record's own frozen terms and, apart, against the current model
  if (str('--predict')) {
    let spec; try { spec = JSON.parse(fs.readFileSync(str('--predict'), 'utf8')); } catch (e) { console.error('cannot read ' + str('--predict') + ': ' + e.message); process.exit(2); }
    const out = [].concat(spec).map(x => FM.rooflinePredict(data, x));
    const bad = out.find(x => x.status !== 'OK');
    if (bad) { console.error('REFUSED: ' + bad.why); process.exit(2); }
    const cp = require('child_process'), git = a => { try { return cp.execFileSync('git', a, { cwd: __dirname, encoding: 'utf8' }).trim(); } catch (e) { return null; } };
    const head = git(['rev-parse', 'HEAD']), dirty = !!git(['status', '--porcelain', '--', 'src', 'data', 'build.py', 'report.js']);
    const recs = out.map(x => Object.assign({ about: 'roofline prediction written BEFORE its run by report.js --roofline --predict; never edit the predicted block: score with --score and add a measured block beside it', written_utc: new Date().toISOString().replace(/\.\d+Z$/, 'Z'), rm_commit: head, rm_dirty: dirty }, x.record));
    const fileOf = r => path.join(__dirname, 'data', 'predictions-roofline-' + r.id + '.json');
    const clash = recs.find(r => !/^[a-z0-9][a-z0-9-]*$/.test(r.id) || fs.existsSync(fileOf(r)));
    if (clash) { console.error('REFUSED: ' + clash.id + (fs.existsSync(fileOf(clash)) ? ' already has a record (a prediction is never rewritten; give the new run a new id)' : ' is not a lower-case dashed id')); process.exit(2); }
    if (args.includes('--dry-run')) { fs.writeSync(1, JSON.stringify(recs, null, 1) + '\n'); process.exit(0); }
    recs.forEach(r => { fs.writeFileSync(fileOf(r), JSON.stringify(r, null, 1) + '\n'); console.log('recorded data/predictions-roofline-' + r.id + '.json at ' + r.written_utc + ' (RM ' + (head || '?').slice(0, 7) + (dirty ? ' dirty' : '') + ')'); });
    process.exit(0);
  }
  if (str('--score')) {
    // the measurement from the flags, else the record's own measured block (added beside the prediction by --write)
    const rec = (data.roofline.predictions || []).find(r => r.id === str('--score')), mb = (rec && rec.measured) || {};
    const mv = num('--measured') !== null && num('--measured') !== undefined ? num('--measured') : mb.value, mu = str('--measured-utc') || mb.measured_utc;
    const sc = FM.rooflineScore(data, rec, mv, mu);
    if (args.includes('--write') && sc.status !== 'REFUSED') {
      const file = path.join(__dirname, rec.file), doc = JSON.parse(fs.readFileSync(file, 'utf8'));
      if (doc.measured) { console.error('REFUSED: ' + rec.file + ' already has a measured block'); process.exit(2); }
      doc.measured = { value: mv, measured_utc: mu, run: str('--run') || null, scored: { status: sc.status, err: sc.err, verdict: sc.attribution && sc.attribution.verdict || null } };
      fs.writeFileSync(file, JSON.stringify(doc, null, 1) + '\n');
    }
    if (args.includes('--json')) { fs.writeSync(1, JSON.stringify(sc, null, 1) + '\n'); process.exit(sc.status === 'REFUSED' ? 2 : 0); }
    if (sc.status === 'REFUSED') { console.log('REFUSED: ' + sc.why); process.exit(2); }
    console.log(sc.id + ': ' + sc.status + ' (predicted ' + f1(sc.predicted) + ', measured ' + f1(sc.measured) + ', ' + pc(sc.err) + ', band +-' + sc.band_pct + ' %); tested term ' + sc.tests_term + (sc.tested_term_needed && sc.tested_term_needed.k ? ' would need x' + sc.tested_term_needed.k.toFixed(2) + ' (' + sc.tested_term_needed.verdict + ')' : ''));
    // the record's frozen attribution first; the current model's reading is printed apart and labelled, never in its place
    [['attribution, as predicted', sc.attribution], ['attribution against the CURRENT model (not the record)', sc.attribution_current]].forEach(([name, a]) => {
      if (!a) return;
      if (a.status !== 'OK') { console.log('  ' + name + ': ' + a.status + ': ' + a.why); return; }
      console.log('  ' + name + ' [' + a.basis + ']: predicted ' + a.predicted_s.toFixed(3) + ' s, measured ' + a.measured_s.toFixed(3) + ' s; ' + a.verdict);
      a.terms.forEach(t => console.log('    ' + t.term + ': ' + (t.k ? 'x' + t.k.toFixed(2) + ' ' : '') + t.verdict));
    });
    process.exit(0);
  }
  if (str('--box')) {
    const q = { box: str('--box'), model: str('--model'), engine: str('--engine'), store: str('--store'), tokens: num('--tokens') || 2048, depth: num('--depth'), chunk: num('--chunk'), ctx: num('--ctx') || 0, unlock: str('--unlock'), draft: args.includes('--draft'),
      placement: str('--placement'), threads: num('--threads'), expert_quant: str('--expert-quant') ? str('--expert-quant').split(',') : undefined };
    const pb = FM.phaseBound(data, q), L = FM.batchLandscape(data, q, { fresh: num('--fresh') });
    if (args.includes('--json')) { fs.writeSync(1, JSON.stringify({ bound: pb, landscape: L }, null, 1) + '\n'); process.exit(0); }
    const show = (name, p) => {
      if (!p) return; if (p.status !== 'OK') { console.log(name + ': UNMODELLED: ' + p.why); return; }
      console.log(name + ': ' + f1(p.tps) + ' tok/s, ' + p.time_s.toFixed(2) + ' s for ' + p.tokens + ' tokens in ' + p.chunks + ' chunk(s) of ' + p.chunk + ' (placement ' + p.placement + ', overlap ' + p.overlap + ', eta ' + p.eta.toFixed(3) + (p.eta_cpu !== p.eta ? ', CPU eta ' + p.eta_cpu.toFixed(3) : '') + (p.cpu_paths ? ', cpu path ' + p.cpu_paths.join(' + ') : '') + '); ' + p.binding.side + ' binds: ' + p.binding.term + ' (' + p.binding.resource + ')');
      p.terms.forEach(t => console.log('   ' + t.id.padEnd(22) + (t.s.toFixed(3) + ' s').padStart(10) + '  ' + t.resource));
      if (p.unmodelled.length) console.log('   not modelled: ' + p.unmodelled.join('; '));
      Object.keys(p.ceilings).forEach(k => { const c = p.ceilings[k]; console.log('   ceiling ' + k + ': ' + c.value + ' ' + c.unit + ' [' + c.key + ', ' + c.state + '] ' + c.tag + (c.fallback ? ' (fallback)' : '') + (c.core_share !== undefined && c.core_share !== 1 ? ' x core share ' + c.core_share.toFixed(2) : '')); });
      (p.shapes || []).forEach(x => console.log('   shape ' + x.card + ' ' + x.line));
    };
    show('prefill bound', pb.prefill.bound); show('prefill predicted', pb.prefill.predicted);
    [['decode batch 1', pb.decode.b1], ['decode batch ' + pb.decode.n, pb.decode.bN]].forEach(([n, d]) => console.log(n + ': ' + (d.status !== 'OK' ? 'UNMODELLED: ' + d.why : 'bound ' + f1(d.tps_per_stream) + ' tok/s a stream, ' + f1(d.tps_total) + ' total; binds: ' + d.binding.term + ' (' + d.binding.resource + '); ' + d.terms.map(t => t.id + ' ' + (t.s * 1e3).toFixed(2) + ' ms').join(', '))));
    console.log(landHead(L)); console.log(landRows(L).join('\n'));
    console.log(explainLines(FM.rooflineExplain(data, q, { agents: num('--agents') || 1, fresh: num('--fresh') })).join('\n'));
    process.exit(0);
  }
  const C = FM.rooflineChecks(data), Ls = (data.roofline.landscapes || []).map(x => Object.assign({ id: x.id, measured: x.measured }, FM.batchLandscape(data, x.query, { prefill_query: x.prefill_query })));
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify({ fits: Object.keys(data.roofline.fits).map(e => Object.assign({ engine: e }, FM.rooflineFit(data, e))), cpu_fits: Object.keys(data.roofline.cpu_fits || {}).map(e => Object.assign({ engine: e }, FM.rooflineFit(data, e, 'cpu'))), checks: C.map(c => Object.assign({}, c, { roof: undefined })), landscapes: Ls }, null, 1) + '\n'); process.exit(0); }
  Object.keys(data.roofline.fits).forEach(e => { const f = FM.rooflineFit(data, e); console.log('fit ' + e + ': ' + (f.status === 'FIT' ? 'eta ' + f.eta.toFixed(4) + ' on ' + f.cells.join(', ') : f.why)); });
  Object.keys(data.roofline.cpu_fits || {}).forEach(e => { const f = FM.rooflineFit(data, e, 'cpu'); console.log('CPU fit ' + e + ': ' + (f.status === 'FIT' ? 'eta ' + f.eta.toFixed(4) + ' (cpu path ' + f.path + ') on ' + f.cells.join(', ') : f.why)); });
  console.log('\nprefill checks (measured / bound / predicted at the fitted eta):');
  C.filter(c => c.phase === 'prefill').forEach(c => console.log('  ' + c.id.padEnd(24) + ' ' + c.role.padEnd(8) + ' T ' + String(c.tokens).padStart(6) + ' ' + (c.unlock || '').padEnd(8) + ' measured ' + f1(c.measured_tps).padStart(5) + '  bound ' + f1(c.bound_tps).padStart(5) + ' (' + (c.bound_binding ? c.bound_binding.term : '-') + ')  predicted ' + f1(c.pred_tps).padStart(5) + ' ' + pc(c.err).padStart(9) +
    '  binds: ' + (c.binding ? c.binding.side + ' / ' + c.binding.term : c.why || '-') + (c.eta_side === 'cpu' ? ' (CPU eta)' : '') + '\n      ' + c.evidence + (c.attribution && c.attribution.status === 'OK' ? '\n      score: ' + c.attribution.verdict + ' [' + c.attribution.terms.map(t => t.term + (t.k ? ' x' + t.k.toFixed(2) : ' -')).join(', ') + ']' : '')));
  console.log('\ndecode checks (bound at the hardware ceilings vs measured):');
  C.filter(c => c.phase === 'decode').forEach(c => console.log('  ' + c.id.padEnd(24) + ' measured ' + f1(c.measured) + '  bound ' + f1(c.bound_tps) + ' (x' + (c.bound_over_measured ? c.bound_over_measured.toFixed(2) : '-') + ')  binds: ' + (c.binding ? c.binding.term + ' (' + c.binding.resource + ')' : c.why)));
  const P = data.roofline.predictions || [];
  console.log('\nroofline prediction records (data/predictions-roofline-*.json, written before their runs): ' + (P.length ? '' : 'none'));
  P.forEach(r => console.log('  ' + r.id + ' ' + r.written_utc + ' RM ' + String(r.rm_commit || '?').slice(0, 7) + ': ' + (r.phase === 'decode' ? 'decode ' + f1(r.predicted.decode_tps) : 'prefill ' + f1(r.predicted.prefill_tps)) + ' tok/s +-' + r.band_pct + ' %, binds ' + r.predicted.binding + '; tests ' + r.tests_term + ': ' + r.hypothesis));
  Ls.forEach(L => { console.log('\n' + L.id + ' ' + landHead(L)); console.log(landRows(L).join('\n')); (L.measured || []).forEach(m => console.log('  measured B ' + m.B + ': ' + JSON.stringify(Object.assign({}, m, { note: undefined, B: undefined })) + ' ' + m.note));
    const x = (data.roofline.landscapes || []).find(y => y.id === L.id); console.log(explainLines(FM.rooflineExplain(data, x.query, { prefill_query: x.prefill_query, agents: x.explain_agents || 1 })).join('\n')); });
  process.exit(0);
}

if (args.includes('--batch')) {
  if (!data.batch) { console.log('batched decode: no data.batch in this build (its ledger rows are not here)'); process.exit(0); }
  const B = data.batch, fits = B.miss_modes.v.map(m => FM.batchFit(data, m));
  const sens = [].concat(...B.miss_modes.v.map(m => B.hit_four_range.v.map(h => FM.batchFit(data, m, h))));
  const tables = fits.map(x => ({ mode: x.mode, table: FM.batchTable(data, x) }));
  if (args.includes('--json')) { fs.writeSync(1, JSON.stringify({ fits, sensitivity: sens.map(s => ({ mode: s.mode, hit4: s.hit4, K: s.K, F: s.F, median_abs_pct: s.median_abs_pct })), tables }, null, 1) + '\n'); process.exit(0); }
  const pct = x => (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %';
  const fk = x => `fixed ${x.K.fixed.toFixed(2)} ms + ${x.K.row.toFixed(2)} ms per row; MTP ${x.F.tau.toFixed(2)} tokens per one-stream step; misses ${(100 * x.F.miss1).toFixed(1)} % + ${(100 * x.F.churn).toFixed(2)} % per extra row + ${(100 * x.F.mpg).toFixed(2)} % per GiB the other rows take`;
  console.log(`batched decode: ${data.models[B.model].name} ${B.store} on ${B.box} (${B.engine}); ${B.rows.length} ledger rows, constants in data.batch`);
  fits.forEach(x => {
    console.log(`fit, misses ${x.mode}: ${fk(x)} (FIT); median |err| ${x.median_abs_pct.toFixed(1)} %, max ${x.max_abs_pct.toFixed(1)} %`);
    x.residuals.forEach(e => console.log(`  ${e.use.padEnd(6)} ${e.id} N ${e.N}: measured ${e.meas.toFixed(1)}, predicted ${e.pred.toFixed(1)} (${pct(e.err)}; ${e.binding})`));
    console.log(`  twin  split / one card at one stream: measured ${x.twin.meas.toFixed(3)}, predicted ${x.twin.pred.toFixed(3)}`);
  });
  const key = B.sensitivity_row;
  sens.forEach(s => {
    const t = FM.batchTable(data, s).find(x => x.config === key.config && x.variant === key.variant && x.ctx === key.ctx);
    console.log(`sensitivity, misses ${s.mode}, four-stream hit ${s.hit4}: ${fk(s)}; median |err| ${s.median_abs_pct.toFixed(1)} %, twin ${s.twin.pred.toFixed(3)}; ${key.config}/${key.variant}/ctx ${key.ctx}: ` + t.steps.map(x => x.N + ': ' + x.total.toFixed(0)).join(', '));
  });
  tables.forEach(({ mode, table }) => {
    console.log(`table, misses ${mode}: total tok/s (per stream) [binding] per stream count ${B.streams.v.join('/')}; target ${B.target_tps.v} tok/s`);
    table.forEach(t => {
      const s0 = t.steps[0], last = t.steps[t.steps.length - 1];
      console.log(`== ${t.config} / ${t.variant} (${t.variant_label}) / ctx ${t.ctx}: first N at ${B.target_tps.v}: ${t.first_n_at_target || 'none'}; row ${s0.row_gib.toFixed(2)} GiB in VRAM` +
        (s0.free_gib === null ? ' (taken from the expert cache)' : `, free ${s0.free_gib.toFixed(1)} GiB`) + `; weights ${s0.weights_gib.toFixed(1)} GiB; RAM at N ${last.N}: ${last.ram_gib.toFixed(1)} GiB`);
      console.log('  ' + t.steps.map(s => `${s.N}: ${s.total.toFixed(0)} (${s.per_stream.toFixed(1)}) [${s.binding}${s.stream ? ', KV streamed' : ''}${s.fits ? '' : ', DOES NOT FIT'}]`).join('; '));
    });
  });
  process.exit(0);
}

// ---------- what we know about a card model: node report.js --card ID [--json] ----------
// data/gpu-findings.json for that gpus[].id, the boxes that hold the model now, and its DPM ramps: where a seat looks first before a
// card move or an experiment on the card (the same findings print as notes when --check places the card)
const ki = args.indexOf('--card');
if (ki >= 0) {
  const gid = args[ki + 1], C = (data.gpu_findings.cards || {})[gid], own = (C && C.ids) || [gid];
  const where = Object.keys(data.boxes).flatMap(b => (data.boxes[b].gpus || []).filter(g => own.indexOf(g.id) >= 0).map(g => b + (g.retired ? ' (retired ' + g.retired.at + ' -> ' + g.retired.to + ')' : '') + (g.measured_as ? ' measured as ' + g.measured_as.join(', ') : '')));
  const ramps = Object.entries(data.engines).flatMap(([e, E]) => { const D = E.rate_own && E.rate_own.dpm && E.rate_own.dpm.cards; return D && D[gid] ? Object.keys(D[gid]).map(g => e + ' governor ' + g + ' (measured on ' + D[gid][g].measured_on + ')') : []; });
  if (!C && !where.length) { console.error('no card ' + gid + ' (cards: ' + Object.keys(data.gpu_findings.cards).join(', ') + ')'); process.exit(2); }
  if (args.includes('--json')) { console.log(JSON.stringify({ card: gid, name: C && C.name, boxes: where, dpm_ramps: ramps, findings: C ? C.findings : [] }, null, 1)); process.exit(0); }
  console.log((C ? C.name : gid) + '\n  boxes: ' + (where.join('; ') || 'none') + '\n  DPM ramps: ' + (ramps.join('; ') || 'none (UNMEASURED: an AMD card pays nothing)'));
  (C ? C.findings : []).forEach(f => console.log('\n- ' + f.id + ' (' + f.date + '): ' + f.fact + '\n  applies: ' + f.applies + '\n  tag: ' + f.tag + (f.cause ? '; cause ' + f.cause.tag + ': ' + f.cause.text + ' (settles: ' + f.cause.settles + ')' : '') + '\n  priced: ' + (f.priced_by || 'no planner term') + '\n  src: ' + f.src + '\n  paths: ' + (f.paths || []).join(', ')));
  if (!C) console.log('\nno findings in data/gpu-findings.json');
  process.exit(0);
}

// ---------- run-ledger accuracy: node report.js --accuracy [runs.jsonl] [--json] ----------
// A launch-time prediction/check (captured by record_run.py from --check --json) is used as recorded; backfilled runs are
// predicted and checked post hoc with today's planner and are labelled so. Speed errors are scored only on runs that went fine
// and carry no confounded caveat (runs/run_caveats.json, read by src/ledger.js).
const ai = args.indexOf('--accuracy');
if (ai >= 0) {
  const file = args[ai + 1] && !args[ai + 1].startsWith('--') ? args[ai + 1] : path.join(__dirname, 'runs', 'runs.jsonl');
  const LED = require('./src/ledger.js'), runs = LED.rows(file);
  // cause labels beside the ledger (runs/labels.json): read from each row's notes and logs, never guessed
  const lf = path.join(path.dirname(file), 'labels.json'), labels = fs.existsSync(lf) ? JSON.parse(fs.readFileSync(lf, 'utf8')) : {};
  const replay = data.accuracy.replay_checks.v;
  const pass = FM.fitPass(data);
  const rows = runs.map(run => {
    const launch = run.prediction && run.prediction.basis === 'launch';
    // today's gate as --check runs it (with the prediction, so mem_cap / ram_fit apply)
    // the recorded recipe plus the depth and streams its timed phase ran at (ACC.replayRecipe)
    const rec = ACC.replayRecipe(run);
    const now = FM.checkRecipe(pass, rec, null, { measured: run.measured }), today = now.checks;
    const pred = launch ? run.prediction : now.prediction || FM.predictRecipe(data, rec);
    // a launch capture keeps its own verdicts; a check added after it (accuracy.replay_checks) is replayed post hoc and labelled
    const ck = run.check && Array.isArray(run.check.checks) ? run.check.checks.concat(today.filter(c => replay.indexOf(c.id) >= 0 && !run.check.checks.some(x => x.id === c.id)).map(c => Object.assign({ replayed: true }, c))) : today;
    const lab = labels[run.id], bad = ACC.wentBad(run, lab);
    const predNow = now.prediction || FM.predictRecipe(data, rec);
    return { id: run.id, when: run.when, box: run.box, model: run.model, engine: run.engine, run, pred, pred_basis: launch ? 'launch' : 'post-hoc', pairs_now: ACC.pairs(run, predNow),
      checks: ck, today, post_run_fallback: today.find(c => c.id === 'fallback') || null,
      launch_checks: run.check ? run.check.checks : null, check_basis: run.check ? 'launch' : 'post-hoc', bad, scored: !bad.length && !LED.caveated(run).length, pairs: ACC.pairs(run, pred),
      causes: [...new Set(ACC.causesOf(lab).map(c => c.class))], disturbed: ACC.disturbed(lab),
      in_sample: (run.tags || []).filter(t => t.startsWith('anchor:')).map(t => t.slice(7)),
      bound_source: (run.tags || []).filter(t => t.startsWith('bound-source:')).map(t => t.slice(13)) };
  });
  const pct = x => x === null ? '-' : ((x >= 0 ? '+' : '') + (100 * x).toFixed(1) + '%');
  const n2 = x => x === null || x === undefined ? '-' : x.toFixed(2);
  const out = { file, built: data.meta.built, calibration: data.meta.calibration || null, runs: [], summary: {}, verdicts: null, unmodelled: [], decision_validation: ACC.decisions(rows) };
  console.log(`== Run ledger accuracy (${rows.length} runs from ${path.relative(process.cwd(), file) || file}; planner data built ${data.meta.built}) ==`);
  console.log('decode: the draft prediction pairs with the primary draft phase (n4), the no-draft prediction with n0. post-hoc = predicted today from the recorded recipe; in-sample = the run is a calibration anchor.');
  console.log('held-out decisions: ' + out.decision_validation.status + (out.decision_validation.why ? ': ' + out.decision_validation.why : ''));
  out.decision_validation.cohorts.forEach(c => console.log('  ' + c.id + ': ' + c.status + (c.status === 'SCORED' ? '; selected ' + c.selected + ', observed best ' + c.observed_best + ', rank ' + c.selected_observed_rank + ', regret ' + c.regret + (c.regret_reason ? ' (' + c.regret_reason + ')' : '') : '; ' + c.reason)));
  // These are separate from post-hoc component summaries below; old rows acquire no invented decision regret.
  console.log('\n-- per run --');
  rows.forEach(r => {
    const d = r.pairs.filter(p => p.metric.startsWith('decode'));
    const tag = [r.pred_basis, r.in_sample.length ? 'in-sample ' + r.in_sample.join('/') : '', r.bad.length ? 'went bad: ' + r.bad.join(', ') : '', !r.bad.length && !r.scored ? 'confounded: not scored' : ''].filter(Boolean).join('; ');
    if (r.pred.status !== 'PREDICTED') { console.log(`${r.id.padEnd(30)} UNMODELLED: ${r.pred.why}` + (d.length ? ` | measured ${d.map(p => p.phase + ' ' + n2(p.meas)).join(', ')}` : '') + ` [${tag}]`); out.unmodelled.push({ id: r.id, why: r.pred.why }); }
    else console.log(`${r.id.padEnd(30)} ` + (r.pairs.length ? r.pairs.map(p => `${p.metric}${p.phase ? '[' + p.phase + ']' : ''} ${n2(p.pred)} vs ${n2(p.meas)}` + (p.pred === null ? ' (UNMODELLED)' : p.pct !== null ? ` ${pct(p.pct)}` : ` (${p.err >= 0 ? '+' : ''}${n2(p.err)})`)).join(', ') : 'nothing measured') + ` [${tag}]`);
    out.runs.push({ id: r.id, box: r.box, model: r.model, engine: r.engine, pred_basis: r.pred_basis, status: r.pred.status, why: r.pred.why, scored: r.scored, bad: r.bad, in_sample: r.in_sample, pairs: r.pairs,
      launch_fallback: (r.launch_checks || []).find(c => c.id === 'fallback') || null, post_run_fallback: r.post_run_fallback });
  });
  out.fallback_receipts = rows.filter(r => r.post_run_fallback).map(r => ({ run_id: r.id, ...r.post_run_fallback }));
  console.log('\n-- post-run fallback receipts (separate from preserved pre-launch verdicts) --');
  out.fallback_receipts.forEach(r => console.log(r.run_id + ': ' + r.status + ' ' + r.detail));
  console.log('\n-- decode error per box / model / engine (runs that went fine; error = (pred - meas) / meas) --');
  const METRICS = ['decode_tps', 'decode_tps_nodraft', 'prefill_tps', 'vram_post_gib'];
  for (const metric of METRICS) {
    const s = ACC.summarize(rows, r => r.box + '/' + r.model + '/' + r.engine, metric);
    out.summary[metric] = s;
    s.forEach(x => console.log(`${metric.padEnd(19)} ${x.key.padEnd(22)} n ${String(x.n).padStart(2)}  median |err| ${x.median_abs_pct.toFixed(1).padStart(5)} %  bias ${(x.bias_pct >= 0 ? '+' : '') + x.bias_pct.toFixed(1)} %`));
  }
  // the same summary with today's planner on every run (launch rows replayed from their recorded recipe): how far the model
  // is off now, beside how far it was off when each run launched
  console.log('\n-- the same with today\'s planner on every run (launch-time rows replayed post hoc) --');
  const NOW = rows.map(r => Object.assign({}, r, { pairs: r.pairs_now }));
  out.summary_now = {};
  for (const metric of METRICS.slice(0, 2)) {
    const s = ACC.summarize(NOW, r => r.box + '/' + r.model + '/' + r.engine, metric);
    out.summary_now[metric] = s;
    s.forEach(x => console.log(`${metric.padEnd(19)} ${x.key.padEnd(22)} n ${String(x.n).padStart(2)}  median |err| ${x.median_abs_pct.toFixed(1).padStart(5)} %  bias ${(x.bias_pct >= 0 ? '+' : '') + x.bias_pct.toFixed(1)} %`));
  }
  out.draft_ratios = ACC.draftRatios(rows, r => r.box + '/' + r.model + '/' + r.engine);
  out.draft_ratios.forEach(x => console.log(`draft speed-up ${x.key.padEnd(22)} measured in-load x${x.median.toFixed(3)} median of ${x.n} (` + x.runs.map(y => y.id.replace(/^droopy-|^snoopy-|^odie-/, '') + ' ' + y.meas.toFixed(2)).join(', ') + `) vs planner x${x.pred === null ? '-' : x.pred.toFixed(3)}`));
  const dist = rows.filter(r => r.disturbed.length);
  out.disturbed = dist.map(r => ({ id: r.id, phases: r.disturbed }));
  console.log(`excluded as disturbed (runs/labels.json, from the run notes): ${dist.length}` + (dist.length ? ' (' + dist.map(r => r.id + ' ' + r.disturbed.join('/')).join(', ') + ')' : ''));
  const V = ACC.verdicts(rows, data.causes);
  out.verdicts = V;
  const line = e => `${e.id}: ` + (e.fail.length ? 'FAIL ' + e.fail.join('/') : 'no FAIL') + (e.unknown.length ? ', UNKNOWN ' + e.unknown.join('/') : '') + (e.bad.length ? ' | went bad: ' + e.bad.join(', ') : '') + (e.causes.length ? ' | cause ' + e.causes.join('/') + (e.matched.length ? ' (decided by ' + e.matched.join('/') + ')' : '') : '') + ` [checks ${e.basis}${e.replayed.length ? ' + ' + e.replayed.join('/') + ' replayed post hoc' : ''}${e.bound_source.length ? '; set the ' + e.bound_source.join('/') + ' bound (hindsight)' : ''}]`;
  console.log('\n-- pre-launch checks vs outcome --');
  console.log(`true positives (FAILed and went bad): ${V.true_positive.length}`); V.true_positive.forEach(e => console.log('   ' + line(e)));
  console.log(`misses (no FAIL but went bad: the next checks to add): ${V.miss.length}`); V.miss.forEach(e => console.log('   ' + line(e)));
  console.log(`false alarms (FAILed but ran fine): ${V.false_alarm.length}`); V.false_alarm.forEach(e => console.log('   ' + line(e)));
  const tpm = V.true_positive.filter(e => e.matched.length);
  console.log(`cause-matched true positives (a FAILing check decides a labelled cause, data.causes): ${tpm.length} of ${V.true_positive.length}` + (tpm.length ? ' (' + tpm.map(e => e.id + ' ' + e.matched.join('/')).join(', ') + ')' : ''));
  // crash/went-bad cause taxonomy: launch-time verdict vs today's gate for the deciding checks
  const TX = ACC.taxonomy(rows, data.causes);
  out.taxonomy = TX;
  console.log('cause taxonomy (runs/labels.json x data.causes; then = the run\'s own checks, now = today\'s gate, hindsight where the term came from that crash):');
  TX.classes.forEach(c => console.log(`   ${c.cls.padEnd(19)} n ${c.n}  decided by ${c.decided_by.join('/') || 'NOTHING before launch'}  caught then ${c.caught_then} / now ${c.caught_now}  (` +
    TX.items.filter(x => x.cls === c.cls).map(x => x.id.replace(/^droopy-|^snoopy-|^odie-/, '') + (c.decided_by.length ? ' [' + x.basis + ': ' + x.then.join(', ') + '; now ' + x.now.join(', ') + ']' : '')).join(', ') + ')'));
  console.log(`   no pre-launch check (stay UNKNOWN causes): ${TX.undecided.join(', ') || 'none'}`);
  // what the replayed checks change: the verdicts on the launch captures alone vs with the replay
  const V0 = ACC.verdicts(rows.map(r => Object.assign({}, r, { checks: r.launch_checks || r.checks.filter(c => replay.indexOf(c.id) < 0) })), data.causes);
  const was = new Set(V0.miss.map(e => e.id)), fa0 = new Set(V0.false_alarm.map(e => e.id));
  out.replay = { checks: replay, misses_now_tp: V.true_positive.filter(e => was.has(e.id)).map(e => ({ id: e.id, matched: e.matched })), new_false_alarms: V.false_alarm.filter(e => !fa0.has(e.id)).map(e => e.id) };
  console.log(`replayed ${replay.join('/')}: misses that become true positives ${out.replay.misses_now_tp.length}` + (out.replay.misses_now_tp.length ? ' (' + out.replay.misses_now_tp.map(e => e.id + (e.matched.length ? ' cause-matched' : ' other cause')).join(', ') + ')' : '') +
    `; new false alarms ${out.replay.new_false_alarms.length}` + (out.replay.new_false_alarms.length ? ' (' + out.replay.new_false_alarms.join(', ') + ')' : ''));
  out.per_check = ACC.perCheck(rows);
  console.log('per check (FAIL & went bad / FAIL & ran fine / passed & went bad):');
  out.per_check.forEach(x => console.log(`   ${x.id.padEnd(9)} ${x.fail_bad.length} / ${x.fail_fine.length} / ${x.pass_bad.length}` + (x.fail_fine.length ? `  false alarms: ${x.fail_fine.join(', ')}` : '')));
  console.log(`clean passes (no FAIL, ran fine): ${V.clean_pass.length}` + (V.clean_pass.length ? ' (' + V.clean_pass.map(e => e.id + (e.unknown.length ? ' UNKNOWN ' + e.unknown.join('/') : '')).join(', ') + ')' : ''));
  // trend: error and gate outcome per time bucket (--bucket day|week; default data.accuracy.trend_bucket)
  const bi = args.indexOf('--bucket'), mode = bi >= 0 ? args[bi + 1] : data.accuracy.trend_bucket.v;
  const T = ACC.trend(rows, r => r.box + '/' + r.model + '/' + r.engine, mode, METRICS);
  const TL = ACC.trend(rows.filter(r => r.pred_basis === 'launch'), r => r.box + '/' + r.model + '/' + r.engine, mode, METRICS);
  out.trend = { all: T, launch_only: TL };
  const cellOf = s => s ? `n ${s.n} ${s.median_abs_pct.toFixed(1)}% (${(s.bias_pct >= 0 ? '+' : '') + s.bias_pct.toFixed(1)})` : '-';
  const ptsOf = x => x.points.map(p => `${p.bucket} ${p.y.toFixed(1)}%` + (p.n !== undefined ? ` n${p.n}` : '')).join(' -> ');
  console.log(`\n-- error trend per ${mode} (median |err| % (bias) of scored runs; gate counts; is the gap shrinking?) --`);
  console.log('bucket'.padEnd(14) + 'runs launch | ' + METRICS.map(k => k.padEnd(24)).join(' ') + ' | gate TP/miss/FA/clean');
  T.buckets.forEach(b => console.log(b.bucket.padEnd(14) + String(b.runs).padStart(4) + String(b.launch).padStart(7) + ' | ' + METRICS.map(k => cellOf(b.metrics[k]).padEnd(24)).join(' ') + ` | ${b.gate.tp}/${b.gate.miss}/${b.gate.false_alarm}/${b.gate.clean}`));
  [['all rows', T], ['launch-time predictions only (post-hoc rows are today\'s planner on old runs)', TL]].forEach(([lab, X]) => {
    console.log(`verdict, ${lab}:`);
    X.overall.filter(o => o.points.length).forEach(o => console.log(`   ${o.metric.padEnd(19)} ${o.verdict}: ${ptsOf(o)}`));
    console.log(`   ${'gate miss share'.padEnd(19)} ${X.gate.verdict}: ${ptsOf(X.gate)}`);
  });
  console.log('per box / model / engine (all rows):');
  T.groups.forEach(g => console.log(`   ${g.metric.padEnd(19)} ${g.key.padEnd(22)} ${g.verdict}: ` + g.points.map(p => `${p.bucket} n${p.n} ${p.y.toFixed(1)}% (${(p.bias >= 0 ? '+' : '') + p.bias.toFixed(1)})`).join(' -> ')));
  // the prediction files re-scored with the per-turn agent model (data/predictions-*.json rescore_turn_model blocks)
  out.agent_turns = FM.agentTurnRescore(data);
  console.log('\n-- agent turn model: prediction files re-scored (turns per agent-minute primary; err = (pred - meas) / meas) --');
  console.log('before = the file as written; after = src/model.js agentReplaySim with every input; held-out = inputs from the scored run swapped for what existed without it');
  const tcell = (x, k) => x.status && x.status !== 'MODEL' ? x.status : `${n2(x[k])} ${pct(x['err_' + k])}`;
  out.agent_turns.forEach(r => {
    console.log(`${r.label} [${r.file}]: measured ${n2(r.measured.turns)} turns/agent-min, ${n2(r.measured.useful)} tok/s`);
    [['before', r.before], ['after', r.after], ['held-out', r.held_out]].forEach(([k, x]) => console.log(`   ${k.padEnd(9)} turns ${tcell(x, 'turns').padEnd(16)} useful ${tcell(x, 'useful').padEnd(16)}` +
      (x.share ? ` decode/prefill/gap ${[x.share.decode, x.share.prefill, x.share.gap].map(s => (100 * s).toFixed(0)).join('/')} %` : '') + (x.bound === 'upper' ? ' (upper bound: no held-out prefix re-read)' : '') +
      (x.in_sample && x.in_sample.length ? ' in-sample: ' + x.in_sample.join('; ') : '')));
  });
  if (args.includes('--json')) { const j = args.indexOf('--json'); const p = args[j + 1] && !args[j + 1].startsWith('--') ? args[j + 1] : null; if (p) fs.writeFileSync(p, JSON.stringify(out, null, 1)); else fs.writeSync(1, JSON.stringify(out, null, 1) + '\n'); }
  process.exit(0);
}

// ---------- layer map, route-trim proposals and the upgrade advisor (src/advisor.js) ----------
const pct = x => (x >= 0 ? '+' : '') + (100 * x).toFixed(1) + ' %';
const rng = (a, f) => a[0].toFixed(f) + (Math.abs(a[1] - a[0]) > 1e-9 ? '-' + a[1].toFixed(f) : '');
function advice(P) {
  const ADV = require('./src/advisor.js');
  const A = ADV.all(data, ADV.ledger(path.join(__dirname, 'runs', 'runs.jsonl')));
  P('\n== Layer map (per-layer sensitivity; PREDICTED quality, calibrated on our KL points) ==');
  A.layer_maps.forEach(m => {
    P(`${data.models[m.model].short}: ${m.status}${m.why ? ' (' + m.why + ')' : ''}, dof ${m.dof}` + (m.alpha !== undefined && m.alpha !== null ? `, CLAIMED scale ${m.alpha.toFixed(3)}` : '') + (m.residual_max ? `, largest residual KL ${m.residual_max.kl.toFixed(4)} / top-1 ${m.residual_max.top1.toFixed(4)}` : ''));
    m.bands.forEach(b => P(`   layers ${b.layers.join('-')}: ${b.fit ? 'fit ' + (b.value ? b.value.kl_per_layer.toFixed(5) + ' KL/layer in gate units' : 'UNKNOWN') : b.value} ${b.provenance}${b.url ? ' ' + b.url : ''}`));
    if (m.unknown_layers.length) P(`   UNKNOWN layers (no band): ${m.unknown_layers.join(', ')}`);
    (m.points || []).forEach(x => P(`   point ${x.run}: 2-bit share ${x.share.toFixed(3)}, map-weighted ${x.eff.toFixed(3)}; MEASURED KL ${x.kl.toFixed(4)} top-1 ${x.top1.toFixed(3)} -> PREDICTED ${x.pred_kl.toFixed(4)} / ${x.pred_top1.toFixed(3)}`));
    (m.claims || []).forEach(x => P(`   claim ${x.what}: CLAIMED KL ${x.claimed_kl} -> map ${x.pred_kl === null ? 'UNKNOWN' : x.pred_kl.toFixed(4)}`));
  });
  P('\n== Route-trim proposals (layer map, least sensitive layers first) ==');
  if (!A.trim.length) P('(none)');
  A.trim.forEach(t => {
    if (t.status !== 'proposed') { P(`${t.box} ${t.model} ${t.base_run}: ${t.status} (${t.why})`); return; }
    const x = t.predicted;
    P(`${t.box} ${t.model} on ${t.base_run} (measured ${t.base_measured.toFixed(2)}): ` + t.trim.map(b => `keep ${b.keep} on ${b.layers[0] === b.layers[1] ? b.layers[0] : b.layers.join('-')}`).join(', '));
    P(`   PREDICTED decode ${x.decode_planner_before.toFixed(2)} -> ${x.decode_planner.toFixed(2)} (${pct(x.gain)}, ~${x.decode_scaled.toFixed(1)} scaled to measured), KL ${x.kl.toFixed(4)}, top-1 ${x.top1.toFixed(3)} (budget KL <= ${t.budget.kl.toFixed(4)}, top-1 >= ${t.budget.top1.toFixed(3)}); quality check ${t.quality_check ? t.quality_check.status : 'none'}; engine ${t.engine_support.status}: ${t.engine_support.src}`);
  });
  const U = A.upgrades;
  P(`\n== Upgrade advisor (binding lane of each box's best quality-passing run; suggest at >= ${(100 * U.settings.suggest_min_gain).toFixed(0)} %) ==`);
  Object.values(U.boxes).forEach(b => {
    if (!b.models.length) { P(`${b.box}: no quality-passing predicted run`); return; }
    b.models.forEach(m => {
      P(`${b.box} ${m.model} ${m.run} (measured ${m.measured_tok_s.toFixed(2)}, planner ${m.predicted_tok_s.toFixed(2)}): binding ${m.binding}; ${m.probe_scale}x probes ` + m.lanes.filter(l => l.gain > 1e-3).map(l => `${l.lane} ${pct(l.gain)}`).join(', '));
      m.parts.forEach(x => P(`   part ${x.id}: ` + (x.status !== 'PREDICTED' ? x.status + ' ' + x.why : `${rng(x.gain.map(g => 100 * g), 1)} % -> ${rng(x.tok_s.scaled_after, 2)} tok/s scaled` + (x.price_usd ? `, $${rng(x.price_usd, 0)} (${x.price_date})` : '') + (x.usd_per_tok_s ? `, $${x.usd_per_tok_s[0].toFixed(0)}-${x.usd_per_tok_s[1] === null ? '?' : x.usd_per_tok_s[1].toFixed(0)} per tok/s` : '') + (x.suggested ? ' SUGGESTED' : ' not suggested: ' + x.why_not.join('; ')) + (x.suggested && x.caveat ? ' | caveat: ' + x.caveat : ''))));
    });
    b.unpriced.forEach(u => P(`   UNPRICED binding lane ${u.lane} ${pct(u.probe_gain)} at ${U.settings.probe_scale}x (${u.model}): no catalog part`));
  });
  P(U.suggestions.length ? 'SUGGESTED: ' + U.suggestions.map(x => `${x.box} ${x.id} ${rng(x.gain.map(g => 100 * g), 1)} %`).join('; ') : 'SUGGESTED: none');
  return A;
}
if (args.includes('--advice')) {
  const A = advice(args.includes('--json') ? () => {} : s => console.log(s));
  if (args.includes('--json')) fs.writeSync(1, JSON.stringify({ layer_map: A.layer_maps, trim_proposals: A.trim, upgrades: A.upgrades }, null, 1) + '\n');
  process.exit(0);
}

function engines(bk, mk, kn) {
  const box = data.boxes[bk];
  const gpus = box.gpus.slice();
  if (kn && kn.moveB70 === bk) gpus.push(data.b70move.gpu);
  const set = new Set();
  gpus.forEach(g => (g.engines || []).forEach(e => set.add(e)));
  return [...set].filter(e => !data.engines[e].no_solver && data.engines[e].types.some(q => !data.types[q].kld || v(data.types[q].kld[data.models[mk].kld_family]) !== null));
}
function run(bk, mk, eng, kn, targets) {
  const ctx = FM.prepare(FM.context(data, bk, mk, eng, kn), data.models[mk].heat.plan_default, data.models[mk].heat.score_default);
  const pts = FM.frontier(ctx);
  const out = { bk, mk, eng, maxTok: Math.max(...pts.filter(p => p.feasible).map(p => p.tokps)), at: {} };
  targets.forEach(T => {
    const r = FM.bestAt(ctx, T, pts);
    out.at[T] = r ? summarize(ctx, r.ev, r.lay) : null;
  });
  out.ctx = ctx;
  return out;
}
function summarize(ctx, ev, lay) {
  const tiers = ctx.tiers.map((t, i) => ({ id: t.id, gib: +(ev.capUse[i] / GiB).toFixed(1), cap: +(t.cap / GiB).toFixed(1), bpw: +ev.avgBpw[i].toFixed(2), heat: +(ev.heatT[i] / ctx.kL * 100).toFixed(1) }));
  let bits = 0, n = 0; for (let e = 0; e < lay.type.length; e++) { bits += v(ctx.data.types[ctx.types[lay.type[e]]].bpw); n++; }
  const checks = FM.checksFor(ctx, lay, ev).map(c => ({ id: c.id, status: c.status, detail: c.detail }));
  return { tokps: +ev.tokps.toFixed(2), quality: +ev.quality.toFixed(2), kld: +ev.kld.toFixed(4), avgBpw: +(bits / n).toFixed(2), lowbit_share: +FM.lowShare(ctx, lay).toFixed(3), tiers, checks };
}
const fmtChecks = a => a && a.checks ? a.checks.map(c => c.id + ' ' + c.status).join(', ') + (a.checks.some(c => c.status !== 'PASS') ? ' | ' + a.checks.filter(c => c.status !== 'PASS').map(c => c.id + ': ' + c.detail).join(' / ') : '') : '';
const fmtAt = a => a ? `${a.tokps.toFixed(1)} tok/s, top-1 ${a.quality.toFixed(1)} %, KLD ${a.kld.toFixed(3)}, ${a.avgBpw} bpw avg, 2-bit reads ${(100 * a.lowbit_share).toFixed(0)} % | ` + a.tiers.filter(t => t.gib > 0).map(t => `${t.id} ${t.gib}G@${t.bpw}b ${t.heat}%`).join(', ') : 'not reachable';

const base = Object.assign({}, data.knobs);
const lines = [];
const P = s => { lines.push(s); console.log(s); };
const result = { built: data.meta.built, best: [], residuals: [], combos: [], owner: null, recipes: [], frontier: [], layer_map: [], trim_proposals: [], upgrades: null };

// one model on one box, solved: node report.js --solve BOX MODEL [--at 20,25] : where the parts of the model go, for each engine that can run it (what the page Recipe Maker did)
const si = args.indexOf('--solve');
if (si >= 0) {
  const [bk, mk] = args.slice(si + 1), speeds = args.includes('--at') ? args[args.indexOf('--at') + 1].split(',').map(Number) : [20, 25];
  if (!data.boxes[bk] || !data.models[mk] || !speeds.every(t => t > 0)) { console.error('usage: node report.js --solve BOX MODEL [--at 20,25]\nboxes: ' + Object.keys(data.boxes).join(', ') + '\nmodels: ' + Object.keys(data.models).join(', ')); process.exit(2); }
  if (!engines(bk, mk, base).length) P(`no engine of this solver runs ${data.models[mk].short} on ${bk}; python3 tools/hillclimb.py fits says what is known`);
  for (const eng of engines(bk, mk, base)) {
    let r;
    try { r = run(bk, mk, eng, Object.assign({}, base), speeds); } catch (e) { P(`${eng}: cannot be solved: ${e.message}`); continue; }
    P(`${data.models[mk].short} on ${bk} with ${eng}: ` + (isFinite(r.maxTok) ? `at most ${r.maxTok.toFixed(1)} tok/s` : 'no layout fits'));
    for (const t of speeds) { P(`  at ${t} tok/s: ${fmtAt(r.at[t])}`); if (r.at[t]) P(`      checks: ${fmtChecks(r.at[t])}`); }
    if (r.ctx.notes.length) P('  ' + r.ctx.notes.join(' '));
  }
  process.exit(0);
}
P('== Calibration (measured -> predicted) ==');
Object.keys(data.cal.boxes).forEach(bk => {
  const c = data.cal.boxes[bk];
  P(`${bk}: CPU efficiency f ${v(c.f).toFixed(3)} (${c.f.tag})` + (c.pmem_bw ? `, PMem rate ${v(c.pmem_bw).toFixed(1)} GB/s FIT` : '') + `, host ms ` + Object.keys(c.host).map(m => `${m} ${v(c.host[m]).toFixed(1)} ${c.host[m].tag}`).join(', ') + (c.split_ms ? `, split GGUF +${v(c.split_ms).toFixed(1)} ms ${c.split_ms.tag}` : '') + (c.draft && Object.keys(c.draft).length ? ', draft x ' + Object.keys(c.draft).map(m => m + ' ' + v(c.draft[m]).toFixed(3)).join(' ') : '') + (c.rms !== undefined ? `, rms log err ${c.rms.toFixed(3)}` : ''));
});
data.cal.rows.forEach(r => { P(`  ${r.id.padEnd(16)} ${r.fit.padEnd(6)} ${r.meas.toFixed(2).padStart(6)} -> ${r.pred.toFixed(2).padStart(6)}  ${(100 * r.resid).toFixed(1).padStart(6)} %  ${r.label}`); result.residuals.push({ id: r.id, fit: r.fit, meas: r.meas, pred: +r.pred.toFixed(3), resid_pct: +(100 * r.resid).toFixed(2), label: r.label }); });

P('\n== Best projected point at 20 and 25 tok/s (default knobs; draft on; host copies kept) ==');
for (const mode of [false, true]) {
  P(mode ? '-- per-expert types (needs the split-expert build) --' : '-- GGUF today: one type per layer tensor, tier per expert --');
  for (const mk of ['v41', 'glm', 'fnx', 'fnxc']) for (const bk of Object.keys(data.boxes)) for (const eng of engines(bk, mk, base)) {
    const kn = Object.assign({}, base, { perExpertTypes: mode });
    const tt = Date.now();
    const r = run(bk, mk, eng, kn, [20, 25]);
    P(`${data.models[mk].short} ${bk} ${eng}: max ${r.maxTok.toFixed(1)} tok/s (${Date.now() - tt} ms)`);
    P(`   @20: ${fmtAt(r.at[20])}`);
    if (r.at[20]) P(`        checks: ${fmtChecks(r.at[20])}`);
    P(`   @25: ${fmtAt(r.at[25])}`);
    if (r.at[25]) P(`        checks: ${fmtChecks(r.at[25])}`);
    if (r.ctx.notes.length) P('   notes: ' + r.ctx.notes.join(' '));
    result.best.push({ model: mk, box: bk, engine: eng, perExpertTypes: mode, max_tokps: +r.maxTok.toFixed(2), at20: r.at[20], at25: r.at[25] });
  }
}

// today's runs and the queued ones against the hard checks
P('\n== Hard checks on 10-17 runs (storage / VRAM peak / -rtr / 2-bit quality gate) ==');
FM.checkRecipes(data).forEach(r => {
  P(`${String(r.when).padEnd(8)} ${r.box}/${r.model} ${r.label}: ${r.outcome}${r.wasted ? ' [cost ' + r.wasted + ']' : ''}`);
  P('   ' + r.checks.map(c => c.id + ' ' + c.status).join(', '));
  r.checks.filter(c => c.status !== 'PASS').forEach(c => P(`     ${c.id}: ${c.detail}`));
  result.recipes.push({ id: r.id, label: r.label, when: r.when, outcome: r.outcome, wasted: r.wasted, checks: r.checks.map(c => ({ id: c.id, status: c.status, detail: c.detail })) });
});

// frontier per box: best quality at each speed target (default knobs; snoopy also with the desktop off the GPU)
P('\n== Frontier per box: best projected top-1 at each speed (all four checks evaluated) ==');
const TG = [6, 8, 10, 15, 20, 25];
for (const bk of Object.keys(data.boxes)) for (const [tag, extra] of [['default knobs', {}], ['desktop off the GPU', { freeDesktop: true }], ['both B70s (the resident service on B70 #2 off)', { freeHousehold: true }]]) {
  if (tag === 'desktop off the GPU' && bk !== 'snoopy') continue;
  if (tag.startsWith('both B70s') && bk !== 'odie') continue;
  for (const mk of ['v41', 'glm', 'fnx', 'fnxc']) for (const pe of [false, true]) {
    const kn = Object.assign({}, base, extra, { perExpertTypes: pe });
    for (const eng of engines(bk, mk, kn)) {
      let r;
      try { r = run(bk, mk, eng, kn, TG); } catch (e) { P(`${bk} ${data.models[mk].short} ${eng}: error ${e.message}`); continue; }
      const name = `${bk} ${data.models[mk].short} ${eng}${pe ? ' per-expert' : ''} (${tag})`;
      if (!isFinite(r.maxTok)) { P(`${name}: no feasible layout`); continue; }
      const cells = TG.filter(T => r.at[T]).map(T => { const a = r.at[T], bad = a.checks.filter(c => c.status !== 'PASS'); return `${T}: ${a.quality.toFixed(1)} % (${a.avgBpw} bpw${bad.length ? ', ' + bad.map(c => c.id + ' ' + c.status).join('/') : ''})`; });
      P(`${name}: max ${r.maxTok.toFixed(1)} tok/s | ` + (cells.join(' · ') || 'none of the targets'));
      result.frontier.push({ box: bk, model: mk, engine: eng, perExpertTypes: pe, knobs: tag, max_tokps: +r.maxTok.toFixed(2), at: Object.fromEntries(TG.filter(T => r.at[T]).map(T => [T, r.at[T]])) });
    }
  }
}

// owner's droopy layout (needs the alloc3 coding set; a build without that input skips it)
if (data.alloc3) {
  const kn = Object.assign({}, base, { perExpertTypes: true });
  const ctx = FM.prepare(FM.context(data, 'droopy', 'v41', 'ik', kn), 'coding_odd', 'coding_even');
  P('\n== Owner layout on droopy (V4.1: hottest coding experts MXFP4 in VRAM, other coding experts in DRAM, the rest MXFP4 in PMem) ==');
  result.owner = {};
  [[false, 'coding experts in DRAM at q3_K'], [true, 'same, leftover DRAM spent on 4-bit']].forEach(([up, label]) => {
    const lay = FM.ownerLayout(ctx, up);
    const s = summarize(ctx, FM.evaluate(ctx, lay), lay);
    P(`   ${label}: ` + fmtAt(s));
    result.owner[up ? 'upgraded' : 'as_stated'] = s;
  });
}

{
  const A = advice(P);
  Object.assign(result, { layer_map: A.layer_maps, trim_proposals: A.trim, upgrades: A.upgrades });
}

if (!quick) {
  P('\n== Knob combinations projecting 20+ (best quality at 20 tok/s) ==');
  const opts = {
    freeDesktop: [false, true], moveB70: ['none', 'snoopy', 'droopy'], addDRAM: [false, true], addOptane: [false, true],
    kernel2x: [false, true], smt: [false, true], perExpertTypes: [false, true]
  };
  const cost = { freeDesktop: 'snoopy desktop off the 3090 Ti (display off, or the desktop on the iGPU)', moveB70: (x, eng) => `move B70 #1 from odie into ${x}` + (eng === 'ik' ? ' + a SYCL/XPU expert worker beside ik (code)' : eng === 'sycl' ? ' (mainline SYCL drives it alone; V4.1 support in mainline UNKNOWN)' : ''), addDRAM: 'buy DRAM', addOptane: 'buy 4 Optane PMem 100 sticks (droopy)', kernel2x: '2x faster CPU expert kernel (code: CLX/AVX-512 kernel work)', smt: 'SMT threads on', perExpertTypes: 'split-expert build (per-expert types, lab notes)' };
  const keys = Object.keys(opts);
  const combos = [];
  const rec = (i, cur) => {
    if (i === keys.length) { combos.push(Object.assign({}, cur)); return; }
    opts[keys[i]].forEach(x => { cur[keys[i]] = x; rec(i + 1, cur); });
  };
  rec(0, {});
  const found = [];
  for (const mk of ['v41', 'glm']) for (const bk of Object.keys(data.boxes)) {
    for (const c of combos) {
      // skip knobs that do nothing on this box
      if (c.freeDesktop && bk !== 'snoopy') continue;
      if (c.addOptane && !(data.boxes[bk].upgrades.pmem)) continue;
      if (c.addDRAM && !(data.boxes[bk].upgrades.dram)) continue;
      if (c.moveB70 !== 'none' && c.moveB70 !== bk) continue;
      if (c.smt && v(data.boxes[bk].cpu.smt_mult) === 1) continue;
      const kn = Object.assign({}, base, c);
      for (const eng of engines(bk, mk, kn)) {
        let r;
        try { r = run(bk, mk, eng, kn, [20]); } catch (e) { continue; }
        if (!r.at[20]) continue;
        const on = keys.filter(k => c[k] && c[k] !== 'none' && !(k === 'perExpertTypes' && !c[k]));
        found.push({ model: mk, box: bk, engine: eng, knobs: on.map(k => k === 'moveB70' ? 'moveB70:' + c[k] : k), n: on.length, takes: on.map(k => typeof cost[k] === 'function' ? cost[k](c[k], eng) : cost[k]), at20: r.at[20] });
      }
    }
  }
  // per model x box: the cheapest combo (fewest knobs) reaching 20, and the best quality
  found.sort((a, b) => b.at20.quality - a.at20.quality);
  const seen = new Set();
  found.forEach(f => {
    const key = f.model + f.box + f.engine + f.knobs.join();
    if (seen.has(key)) return; seen.add(key);
    result.combos.push(f);
  });
  P(`(${found.length} feasible combos)`);
  ['v41', 'glm'].forEach(mk => {
    P(`-- ${data.models[mk].short}: top by quality --`);
    result.combos.filter(f => f.model === mk).slice(0, 6).forEach(f => P(`   ${f.box}/${f.engine} [${f.knobs.join(', ') || 'no changes'}]: ${fmtAt(f.at20)}`));
    P(`-- ${data.models[mk].short}: fewest changes --`);
    result.combos.filter(f => f.model === mk).slice().sort((a, b) => a.n - b.n || b.at20.quality - a.at20.quality).slice(0, 6).forEach(f => P(`   ${f.box}/${f.engine} [${f.knobs.join(', ') || 'no changes'}]: ${fmtAt(f.at20)}`));
  });
}
P(`\n(total ${Date.now() - t0} ms)`);
const ji = args.indexOf('--json');
if (ji >= 0) fs.writeFileSync(args[ji + 1], JSON.stringify(result, null, 1));
