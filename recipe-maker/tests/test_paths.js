#!/usr/bin/env node
// Summit paths (src/paths.py, src/paths.js): the seeded targets load, and report.js --paths prints every node.
// Run: node tests/test_paths.js (needs data.json: python3 build.py)
'use strict';
const assert = require('assert');
const fs = require('fs'), path = require('path'), cp = require('child_process');
const ROOT = path.join(__dirname, '..');
const FP = require(path.join(ROOT, 'src', 'paths.js'));
const data = JSON.parse(fs.readFileSync(path.join(ROOT, 'data.json'), 'utf8'));
let n = 0;
const t = (name, fn) => { fn(); n++; console.log('ok ' + name); };

t('build.py loads the three seeded targets with the serving-lever catalog', () => {
  assert.ok(data.paths && data.paths.catalog, 'data.paths (build.py from data/paths/)');
  assert.deepStrictEqual(data.paths.targets.map(x => x.id).sort(), ['ds41-one-agent', 'glm53-batched', 'qfn-odie-agents']);
  assert.deepStrictEqual(data.paths.catalog.exclusive_kinds, ['engine', 'quant']);
});

t('report.js --paths prints every node and --json round-trips data.paths', () => {
  const out = cp.execFileSync('node', [path.join(ROOT, 'report.js'), '--paths'], { cwd: ROOT, encoding: 'utf8' });
  data.paths.targets.forEach(x => x.nodes.forEach(nd => assert.ok(out.includes('  ' + nd.id + ' ['), nd.id)));
  assert.match(out, /d3 \[open\] <- d2/);
  assert.match(out, /odie-cpulane \[parked\] <- odie-sycl/);
  const j = JSON.parse(cp.execFileSync('node', [path.join(ROOT, 'report.js'), '--paths', '--json'], { cwd: ROOT, encoding: 'utf8' }));
  assert.deepStrictEqual(j.targets.map(x => x.id), data.paths.targets.map(x => x.id));
});

t('no data/paths: the text says so instead of throwing', () => {
  const empty = Object.assign({}, data, { paths: null });
  assert.strictEqual(typeof FP.text(empty), 'string');
});

console.log(n + ' passed');
