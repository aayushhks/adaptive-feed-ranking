import {model, metrics, axis, isMetric} from "./report.js";
import type {DashboardModel, Metric} from "./report.js";
import {parseSequence,parseHttpReplay,parseCombined} from "./schema.js";
import {combinedView} from "./combined-view.js";
let entire:ReturnType<typeof parseCombined>|undefined;
import {sequenceView} from "./sequence-view.js";
let followup:ReturnType<typeof parseSequence>|undefined;
let httpReplay:ReturnType<typeof parseHttpReplay>|undefined;

function $(selector: string): HTMLElement {
  const node = document.querySelector(selector);
  if (!(node instanceof HTMLElement)) throw new Error("Missing dashboard element: " + selector);
  return node;
}
const count = (n: number) => n.toLocaleString("en-US");
const entities: Record<string, string> = {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"};
const esc = (s: string) => s.replace(/[&<>"']/g, c => entities[c] ?? c);
const date = (value: string) => new Intl.DateTimeFormat("en-US", {month:"short", day:"numeric", year:"numeric", timeZone:"UTC"}).format(new Date(value));
const signed = (v: number) => (v > 0 ? "+" : "") + v.toFixed(5);
const stat = (label: string, value: string, sub: string) => `<div class="stat"><span>${label}</span><strong>${value}</strong><small>${sub}</small></div>`;
const intro = (kicker: string, title: string, description: string) => `<div class="intro"><div><p class="eyebrow">${kicker}</p><h1>${title}</h1><p>${description}</p></div><span class="run-date">${date(data.report.finished_utc)} · UTC</span></div>`;
const facts = (pairs: ReadonlyArray<readonly [string, string | number]>) => '<dl class="detail-list">' + pairs.map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join("") + "</dl>";
let data: DashboardModel;
let metric: Metric = "ndcg20";

function overview() {
  const {test:t, comparison:c, rows, gain} = data;
  const itemWon = t.adaptive_neural_requests === 0 && t.adaptive_minus.itemcf.delta_ndcg20 === 0;
  return intro("Original experiment / five-feature MLP", "Ranking benchmark", "Does a personalized feed need a neural reranker on every request? Compare four policies on KuaiRand-Pure.") +
    `<div class="stats">${stat("Training impressions",count(c.train_impressions),"Ordinary-exposure logs")}${stat("Held-out requests",count(t.requests_per_policy),"Evaluated per policy")}${stat("Scored users",count(t.scored_users),"Eligible for NDCG@20")}</div>
    <div class="split"><section class="panel" aria-labelledby="comparison"><h2 id="comparison">Policy comparison</h2><p class="sub">Ranking quality and warm, in-process latency on the test split.</p>
    <div class="seg" role="group" aria-label="Comparison metric">${Object.entries(metrics).map(([k,m])=>`<button type="button" data-metric="${k}" aria-pressed="${k===metric}">${m.label}</button>`).join("")}</div>
    <div id="plot" aria-live="polite"></div></section>
    <aside class="decision"><div><span class="tag">Model decision</span><h2>${itemWon ? "Ship item-to-item." : "Compare the tradeoffs."}</h2>
    <p>${itemWon ? "The router matched the simpler model. No validation band justified the extra neural pass." : "Check the validation bands to see where the router selected its neural path."}</p></div>
    <div class="route-summary"><strong>${count(t.adaptive_neural_requests)} <small>/ ${count(t.requests_per_policy)}</small></strong><span>Requests routed to neural</span></div>
    <a href="#routing">Inspect routing decisions</a></aside></div>
    <section class="panel space"><h2>Results by policy</h2><p class="sub">${gain === null ? "Relative improvement is undefined because the popularity score is zero." : `Item-to-item scored ${Math.abs(gain).toFixed(1)}% ${gain>=0?"higher":"lower"} than popularity on offline NDCG@20.`} This is not an online engagement lift.</p>
    <div class="table-wrap"><table aria-label="Held-out policy results"><thead><tr><th scope="col">Policy</th><th scope="col">NDCG@20</th><th scope="col">p50 (ms)</th><th scope="col">p95 (ms)</th></tr></thead>
    <tbody>${rows.map(r=>`<tr><td>${r.name}<small>${r.kind}</small></td><td>${r.ndcg20.toFixed(5)}</td><td>${r.p50_ms?.toFixed(3) ?? "Not timed"}</td><td>${r.p95_ms?.toFixed(3) ?? "Not timed"}</td></tr>`).join("")}</tbody></table></div></section>`;
}
function plot() {
  const m = metrics[metric], {end,ticks} = axis(data.rows.map(r=>r[metric]));
  $("#plot").innerHTML = `<div class="chart" role="img" aria-label="${m.label}: ${data.rows.map(r=>r.name+" "+(r[metric]?.toFixed(m.digits)??"not timed")).join(", ")}">${data.rows.map(r=>{
    const v=r[metric];return `<div class="barrow"><span>${r.name}</span><div class="track">${v==null?"":`<div class="fill ${r.id}" style="width:${v/end*100}%"></div>`}</div><span class="v">${v==null?"Not timed":v.toFixed(m.digits)}</span></div>`}).join("")}</div>
    <div class="axis" aria-hidden="true"><span></span><div>${ticks.map(n=>`<span>${Number(n.toPrecision(3))}</span>`).join("")}</div></div>
    <p class="note"><strong>${m.hint}.</strong> ${metric==="ndcg20" ? "NDCG@20 rewards relevant items that appear nearer the top." : "Milliseconds per request after warmup; popularity was not timed."}</p>`;
  document.querySelectorAll<HTMLButtonElement>("button[data-metric]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.metric===metric)));
}
function routing() {
  const {comparison:c, test:t, bands} = data;
  return intro("Policy / diagnostics", "Routing analysis", "The router decides from a user’s prior positive interactions. Its choices were learned on validation and frozen before testing.") +
    `<div class="stats">${stat("Neural routes",count(t.adaptive_neural_requests),"Held-out requests")}${stat("Minimum band size",count(c.min_validation_users),"Scored validation users")}${stat("Required gain","+"+c.ndcg_margin.toFixed(3),"Absolute NDCG@20")}</div>
    <section class="panel"><h2>Decisions by history band</h2><p class="sub">Validation gain is neural minus item-to-item. A band must exceed the gain threshold and meet the sample minimum to switch.</p>
    <div class="table-wrap"><table aria-label="Routing decisions by prior positive interactions"><thead><tr><th scope="col">Prior positives</th><th scope="col">Validation users scored</th><th scope="col">Validation gain</th><th scope="col">Chosen policy</th><th scope="col">Test requests</th></tr></thead><tbody>
    ${bands.map(b=>`<tr><td>${esc(b.name)}</td><td>${count(b.n)}</td><td>${signed(b.validation_delta)}</td><td><span class="badge">${b.use_neural?"Neural":"Item-to-item"}</span></td><td>${count(b.requests)}</td></tr>`).join("")}</tbody></table></div></section>
    <section class="panel space"><h2>How certain is the difference?</h2><p class="sub">Paired user-bootstrap intervals on the held-out test set, conditional on these fitted models.</p>
    <div class="table-wrap"><table aria-label="Paired quality differences"><thead><tr><th scope="col">Comparison</th><th scope="col">Δ NDCG@20</th><th scope="col">95% interval</th></tr></thead><tbody>${([["itemcf","Item-to-item"],["neural","Neural"]] as const).map(([id,n])=>{
    const v=t.adaptive_minus[id];return `<tr><td>Adaptive minus ${n}</td><td>${signed(v.delta_ndcg20)}</td><td>${v.paired_user_ci95.map(signed).join(" to ")}</td></tr>`}).join("")}</tbody></table></div></section>`;
}
function evidence() {
  const {report:r, reload:s, comparison:c, parityTotal} = data, env=r.environment;
  return intro("Reproducibility / evidence", "Run evidence", "Inspect how the benchmark was run, what the metrics cover, and whether the saved model reproduced its rankings.")+
  `<div class="stats">${stat("Exact reloads",count(s.exact_ranked_lists)+" / "+count(parityTotal),"Top-20 lists matched")}${stat("MLP examples",count(c.neural_training_impressions),"Supervised examples used")}${stat("Candidate budget",count(c.budget),"Per request")}</div>
  <div class="two"><section class="panel"><h2>Run environment</h2>${facts([["Dataset",esc(r.dataset)],["Run date (UTC)",date(r.finished_utc)],["Processor",esc(env.cpu)],["Runtime","Python "+esc(env.python)+" · "+esc(env.os)],["Numerical threads",env.numerical_threads],["Seed",c.seed]])}</section>
  <section class="panel"><h2>Source files</h2><p class="sub">These are the same aggregate reports used to draw the dashboard.</p>
  <a class="resource" href="./reports/kuairand-pure.json" download>Benchmark JSON<small>Metrics, routing bands, confidence intervals, and hashes</small></a>
  <a class="resource" href="./reports/reload.json" download>Reload check JSON<small>Snapshot checksum and exact-list parity</small></a>
  <a class="resource" href="https://github.com/aayushhks/adaptive-feed-ranking#run">Reproduce the benchmark<small>Source code and commands on GitHub</small></a></section></div>
  <section class="panel space"><h2>Measurement boundaries</h2><p class="sub">Only ordinary-exposure logs were used. Training preceded validation and test, with ${count(c.overlap_removed)} overlapping rows removed. Quality is averaged over users with an eligible positive; latency includes requests without one.</p>
  <p class="sub">Times are warm, local measurements, not HTTP response times. Small timing differences are not evidence of a speedup. No online A/B test or causal CTR lift is reported.</p><p class="note"><strong>Dataset SHA-256:</strong> <code>${esc(r.archive_sha256)}</code></p></section>`;
}
function render() {
  const sequence=()=>followup?sequenceView(followup,httpReplay):'<p class="fatal">The sequence report could not be loaded. The original benchmark is still available in Overview.</p>';
  const combined=()=>entire?combinedView(entire):'<p class="fatal">Combined report unavailable. The original studies remain in the navigation.</p>';
  const views={overview,routing,evidence,sequence,combined}, raw=location.hash.slice(1), view=raw==="routing"||raw==="evidence"||raw==="overview"||raw==="sequence"?raw:"combined";
  $("#content").innerHTML=views[view](); if(view==="overview")plot();
  const link=document.querySelector<HTMLAnchorElement>("header a.source");
  if(link) link.href=view==="combined"?"./reports/combined.json":view==="sequence"?"./reports/sequence-study.json":"./reports/kuairand-pure.json";
  document.querySelectorAll<HTMLAnchorElement>("a[data-view]").forEach(a=>{if(a.dataset.view===view)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");});
  document.title=({overview:"Ranking benchmark",routing:"Routing analysis",evidence:"Run evidence",sequence:"Sequence study",combined:"Combined feed"}[view])+" · Feedrank";
}
$("#content").addEventListener("click", event => {
  if (!(event.target instanceof Element)) return;
  const key = event.target.closest<HTMLButtonElement>("button[data-metric]")?.dataset.metric;
  if (isMetric(key)) { metric = key; plot(); }
});
async function read(name: "kuairand-pure.json" | "reload.json" | "sequence-study.json" | "sequence-http.json" | "combined.json"): Promise<unknown> {
  const response = await fetch("./reports/" + name);
  if (!response.ok) throw new Error("Report unavailable: " + name);
  return response.json();
}
try {
  data=model(...await Promise.all([read("kuairand-pure.json"),read("reload.json")]));
  try { entire=parseCombined(await read("combined.json"),data.report.archive_sha256); } catch { /* other reports remain available */ }
  try { followup=parseSequence(await read("sequence-study.json"),data.report.archive_sha256); } catch { /* v1 remains available */ }
  if(followup) try { httpReplay=parseHttpReplay(await read("sequence-http.json"),followup); } catch { /* quality remains available */ }
  render();$("#loading").hidden=true;$("#content").hidden=false;
  $(".skip").addEventListener("click",event=>{event.preventDefault();$("#main").focus();});
  addEventListener("hashchange",()=>{render();window.scrollTo(0,0);$("#main").focus({preventScroll:true});});
} catch {
  $("#loading").className="fatal";$("#loading").textContent="The benchmark reports could not be loaded. Refresh the page or use Download report to inspect the original data.";
}
