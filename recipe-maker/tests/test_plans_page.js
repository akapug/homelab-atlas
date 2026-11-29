'use strict';
// Execute the actual page's renderer and storage helpers. No DOM shim claims browser QA.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../src/path-tree.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(script.replace('/*DATA*/null', '{}')); // syntax of the entire shipped script
const esc = script.match(/^const esc=.*$/m)[0];
const render = script.slice(script.indexOf('function planHtml('), script.indexOf('function render('));
const storage = script.slice(script.indexOf("const LS="), script.indexOf('const esc='));
const fixture = {
 id:'plan', goal:'A <hypothesis> & its evidence', binds:{models:['m']},
 steps:[{id:'measure',state:'failed',do:'<img src=x onerror=bad()>',gate:'fixed > bar',falsifier:'fails < bar',
         needs:[],updated:'2026-11-17',evidence:[{src:'results/control.json'}]}],
 leads:[{id:'method',url:'https://arxiv.org/abs/2403.00745',read_level:'abstract',status:'untested',claim:'claim only',cost:'unknown',fit:'unproven'}],
 frontier:{state:'blocked',next:null,blocked:[{step:'follow',needs:['plan:measure']}],failed:['measure'],age_days:7,stale:true}
};
const context = vm.createContext({fixture});
vm.runInContext(esc+'\n'+render+'\nglobalThis.output=planHtml(fixture,"model");',context);
assert(context.output.includes('A &lt;hypothesis&gt; &amp; its evidence'));
assert(context.output.includes('&lt;img src=x onerror=bad()&gt;'));
assert(!context.output.includes('<img'));
for (const expected of ['STALE','Blocked: follow needs plan:measure','Failed gates: measure',
                        'Evidence: results/control.json','abstract','untested','not local results',
                        'model-plan-plan','Owed next:</b> blocked']) assert(context.output.includes(expected),expected);
fixture.steps[0].state='todo';fixture.frontier.next=fixture.steps[0];fixture.frontier.next_age_days=2;
vm.runInContext('globalThis.output=planHtml(fixture,"model");',context);
assert(context.output.includes('measure (step age 2d)'));
for (const raw of [null,'not JSON','{}','["open"]']) {
 const storageContext = vm.createContext({localStorage:{getItem(){return raw},setItem(){throw Error('denied')}}});
 vm.runInContext(storage+'\nsave();globalThis.savedDim=[...dimStates];',storageContext);
 assert.equal(storageContext.savedDim.length,raw==='["open"]'?1:0);
}
const denied = vm.createContext({localStorage:{getItem(){throw Error('denied')},setItem(){throw Error('denied')}}});
vm.runInContext(storage+'\nsave();globalThis.state={dim:dimStates.size,folds:collapsed.size,focus};',denied);
assert.equal(denied.state.dim,0);assert.equal(denied.state.folds,0);assert.equal(denied.state.focus,'');
console.log('PASS: actual plan renderer escapes content, retains evidence/blockers/read levels; blocked or malformed storage does not break it');
