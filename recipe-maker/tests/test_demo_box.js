'use strict';
const assert = require('assert').strict;
const {execFileSync} = require('child_process');
const FM = require('../src/model.js'), data = require('../data.json');
const key = 'dell-3620-1', box = data.boxes[key];
assert(box, 'Dell probe was skipped');
assert.equal(box.gpus.length, 0, 'slot candidates must never become installed GPUs');
assert.deepEqual(box.slot_options.map(x => x.id).sort(), ['m60','mi25','mi50','p100','p40']);
const plan = FM.demoBox(data), row = (card, layout) => plan.rows.find(r => r.card === card && r.layout === layout);
assert.equal(plan.rows.length, 11);
assert.equal(row('m60','whole').status, 'INFEASIBLE');
assert(!row('m60','whole').one, 'M60 has two independent 8 GiB devices');
const cpu = row('none','cpu');
assert.equal(cpu.prompt_tokens, 512);
assert.equal(cpu.one.evidence, 'seen');
assert.deepEqual([cpu.one.low, cpu.one.mid, cpu.one.high], [9.95, 10.02, 10.10]);
assert.equal(cpu.usd_one.mid, cpu.price / cpu.one.mid);
assert.equal(cpu.one_forecast.mid, FM.predictRecipe(data,cpu.recipe).decode_tps);
assert.equal(cpu.solo_error_pct, 10.3);
for (const r of plan.rows.filter(r => r.status !== 'INFEASIBLE')) {
  assert.equal(r.status, 'PREDICTED');
  for (const metric of ['one','four','prompt','watts','usd_one','usd_four']) {
    const b = r[metric];
    assert(b && b.src && b.low > 0 && b.low <= b.mid && b.mid <= b.high && Number.isFinite(b.high), r.card + ' ' + metric);
  }
  assert(Math.abs(r.usd_one.low - r.price / r.one.high) < 1e-8);
  assert(Math.abs(r.usd_four.high - r.price / r.four.low) < 1e-8);
  if (r.layout === 'split') assert(r.gpu_layers > 0 && r.gpu_layers < 40 && r.gpu_gib <= r.vram_gib);
  const direct = FM.predictRecipe(data,r.recipe);
  assert.equal(direct.decode_tps,(r.one_forecast || r.one).mid);
  assert.equal(r.decode_tps,r.one.mid);
  assert.equal(direct.prefill_tps,r.prompt.mid);
  assert(FM.checkRecipe(data,r.recipe).checks.some(c => c.status === 'FAIL'), 'paper forecast is never a launch permit');
}
const mi = row('mi50','whole');
assert.equal(mi.one.mid,62 * .85);
const paper = FM.checkRecipes({...data, recipes:[{recipe:mi.recipe}]});
assert.equal(paper[0].checks.find(c => c.id === 'paper_only').status, 'FAIL');
assert.equal(mi.one.low,40 * .6);
assert.equal(FM.predictRecipe(data,{...mi.recipe,box:'lassie'}).status,'UNMODELLED');
assert.equal(FM.predictRecipe(data,{...mi.recipe,card:'m60'}).status,'INFEASIBLE');
assert.equal(FM.predictRecipe(data,{...mi.recipe,card:['mi25','mi50']}).status,'UNMODELLED');
assert.equal(FM.predictRecipe(data,{...mi.recipe,model:'glm'}).status,'UNMODELLED');
assert(plan.checks.some(c => c.status === 'OUT' && c.observed === 580 && c.original.high === 500 && c.revised.high >= 580));
const draft = plan.checks.find(c => c.label.includes('draft / plain'));
assert.equal(draft.original.mid, 1.2);
assert.equal(draft.observed, +(12.79181 / 9.95654).toFixed(3));
assert.equal(draft.status, 'IN');
assert(plan.checks.some(c => c.observed === 75.2 && c.status === 'IN'));
assert(plan.checks.some(c => c.observed === 7.16 && c.status === 'IN'));
const run = (...args) => JSON.parse(execFileSync(process.execPath,['report.js','--demo-box','--json',...args],{cwd:require('path').join(__dirname,'..')}));
assert.deepEqual(run(),plan);
const costlier = run('--base-usd','400');
assert.equal(costlier.rows.find(r => r.card === 'none').price,400);
assert.throws(() => FM.demoBox(data,-1));
// Run the real app and its change handlers without requiring a browser on every test node.
// test_page_browser.py separately checks the generated page in Chromium.
const app = {clientWidth: 960, querySelectorAll: () => []}, handlers = {};
const document = {documentElement:{removeAttribute() {}}, addEventListener() {},
  createElement: () => ({getContext: () => ({measureText: s => ({width:s.length * 7})})}),
  getElementById(id) {
    if (id === 'app') return app;
    if (['c-box','demo-card','demo-base'].includes(id)) return {addEventListener: (ev,fn) => {handlers[id] = fn;}};
    return null;
  }};
const window = {FIT_DATA:data,FitModel:FM,FitPaths:require('../src/paths.js'),addEventListener() {}};
require('vm').runInNewContext(require('fs').readFileSync(require.resolve('../src/app.js'),'utf8'), {
  window,document,location:{search:'?box=dell-3620-1',hash:''},URLSearchParams,performance,
  getComputedStyle: () => ({getPropertyValue: () => '',fontFamily:'sans-serif'}),
  setTimeout: f => f(),clearTimeout() {}
});
assert.match(app.innerHTML,/id="demo-card"/);
assert.match(app.innerHTML,/52\.70/);
handlers['demo-card']({target:{value:'m60'}});
handlers['demo-base']({target:{valueAsNumber:200}});
const part = app.innerHTML.split('id="demo"')[1].split('</section>')[0];
assert.match(part,/INFEASIBLE/);
assert.match(part,/seen<\/span>.*10\.02.*Forecast.*11\.05.*10\.3% high/);
assert.match(part,/245\.00/);
assert(!part.includes('MI50 · whole'));
handlers['c-box']({target:{value:'droopy'}});
assert.match(app.innerHTML,/id="plot"/);
box.dram.bw.v /= 2;
assert(FM.demoBox(data).rows.find(r => r.layout === 'cpu').one.mid < row('none','cpu').one.mid);
console.log('Demo box: pricing, holdouts, capacity, CLI and launch separation passed');
