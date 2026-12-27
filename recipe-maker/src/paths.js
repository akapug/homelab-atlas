// Summit paths (data.paths, src/paths.py) as text: node report.js --paths
'use strict';
const fv = x => { if (!x || x.v === null || x.v === undefined) return '-'; const r = y => (Math.abs(y) >= 100 ? y.toFixed(0) : y.toFixed(1)); return Array.isArray(x.v) ? r(x.v[0]) + '-' + r(x.v[1]) : r(x.v); };
const tagShort = x => !x ? '' : x.tag === 'MEASURED' ? 'measured' : x.tag === 'PREDICTED' ? 'predicted' : 'unknown';
const headOf = nd => nd.head === null || nd.head === undefined ? null : nd.points.find(p => p.agents === nd.head);

function text(data) {
  const P = data.paths;
  if (!P) return 'no summit paths in this build (data/paths/)';
  return P.targets.map(t => {
    const lines = [`${t.label} (${t.file}): ${t.nodes.length} nodes, ${(t.edges || []).length} edges, ${(t.never_composed || []).length} lever pairs never composed`];
    t.nodes.forEach(nd => {
      const p = headOf(nd);
      lines.push(`  ${nd.id} [${nd.verdict.state}]${(nd.parents || []).length ? ' <- ' + nd.parents.join(', ') : ''}: ${nd.levers.join(' + ')}` +
        (p ? `; head ${p.agents} agents: ${fv(p.per_agent)} each, ${fv(p.aggregate)} total (${tagShort(p.aggregate)})` : ''));
    });
    return lines.join('\n');
  }).join('\n\n');
}

module.exports = { text, headOf };
