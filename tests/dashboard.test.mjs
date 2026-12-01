import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {model, axis} from "../dashboard/report.mjs";
const read = name => JSON.parse(readFileSync(new URL("../benchmarks/" + name, import.meta.url)));
const r = read("kuairand-pure.json"), s = read("reload.json"), m = model(r, s);
test("quality and latency come directly from the measured policies", () => {
  assert.equal(m.rows.length, 4);
  assert.equal(m.rows[0].ndcg20, r.popularity.test.ndcg20);
  assert.equal(m.rows[0].p95_ms, null);
  for (const row of m.rows.slice(1)) for (const k of ["ndcg20", "p50_ms", "p95_ms"])
    assert.equal(row[k], r.comparison.test.metrics[row.id][k]);
});
test("history bands reconcile to the test and reload totals", () => {
  assert.equal(m.bands.reduce((n,b)=>n+b.requests,0), m.test.requests_per_policy);
  assert.equal(m.bands.reduce((n,b)=>n+(b.use_neural?b.requests:0),0), m.test.adaptive_neural_requests);
  assert.equal(m.parityTotal, s.exact_ranked_lists);
});
test("chart scale covers all measured values and ignores unmeasured ones", () => {
  for (const metric of ["ndcg20","p50_ms","p95_ms"]) {
    const values=m.rows.map(row=>row[metric]), {ticks,end}=axis(values);
    assert.equal(ticks[0],0); assert.equal(ticks.at(-1),end);
    assert.ok(end>=Math.max(...values.filter(Number.isFinite)));
  }
});
test("reject unrelated or incomplete reports instead of drawing fake zeroes", () => {
  assert.throws(()=>model(r, {...s, dataset_sha256:"wrong"}), /different datasets/);
  const broken=structuredClone(r); delete broken.comparison.test.metrics.neural.p95_ms;
  assert.throws(()=>model(broken,s), /incomplete/);
});
