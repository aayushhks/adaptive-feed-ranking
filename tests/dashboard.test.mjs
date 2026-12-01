import test from "node:test";
import assert from "node:assert/strict";
import {mkdtempSync, readFileSync, readdirSync, writeFileSync, unlinkSync, rmdirSync} from "node:fs";
import {join} from "node:path";
import {tmpdir} from "node:os";
import {fileURLToPath} from "node:url";
import {model, axis, isMetric} from "../dist/report.js";
import {build, publicFiles, reports} from "../dashboard/build.mjs";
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
  assert.throws(()=>model(r, {...s, dataset_sha256:"0".repeat(64)}), /different datasets/);
  const broken=structuredClone(r); delete broken.comparison.test.metrics.neural.p95_ms;
  assert.throws(()=>model(broken,s), /incomplete/);
});
test("runtime schema rejects invalid routing decisions and intervals", () => {
  const bad = structuredClone(r);
  bad.comparison.selected_rule["0"].use_neural = "false";
  assert.throws(() => model(bad, s), /use_neural/);
  const inverted = structuredClone(r);
  inverted.comparison.test.adaptive_minus.neural.paired_user_ci95 = [1, -1];
  assert.throws(() => model(inverted, s), /interval/);
});
test("UI rejects unknown metric keys and handles a zero baseline", () => {
  assert.equal(isMetric("p95_ms"), true);
  for (const bogus of [undefined, "other", "toString"]) assert.equal(isMetric(bogus), false);
  const zero = structuredClone(r); zero.popularity.test.ndcg20 = 0;
  assert.equal(model(zero,s).gain, null);
});
test("static deployment contains only compiled assets and byte-identical public reports", () => {
  const out = new URL("../dist/", import.meta.url);
  const paths = readdirSync(out, {recursive:true}).map(String).map(s=>s.replaceAll("\\","/"));
  assert.deepEqual(paths.sort(), [...publicFiles,"reports"].sort());
  for (const name of reports)
    assert.deepEqual(readFileSync(new URL("reports/"+name,out)),readFileSync(new URL("../benchmarks/"+name,import.meta.url)));
  const page = readFileSync(new URL("index.html", out), "utf8");
  assert.match(page, /type="module" src="\.\/app\.js"/);
});
test("build refuses to overwrite source or include unrelated output files", () => {
  for (const dir of ["../","../benchmarks","../data/nested"])
    assert.throws(()=>build(fileURLToPath(new URL(dir,import.meta.url))), /separate output directory/);
  const tmp = mkdtempSync(join(tmpdir(),"feedrank-test-")), file = join(tmp,"training.csv");
  try {
    writeFileSync(file,"keep local");
    assert.throws(()=>build(tmp), /unrelated/);
    assert.equal(readFileSync(file,"utf8"), "keep local");
  } finally { unlinkSync(file); rmdirSync(tmp); }
});
