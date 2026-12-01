import {historyBands, type parseSequence, type parseHttpReplay} from "./schema.js";
type Report=ReturnType<typeof parseSequence>;
const num=(n:number)=>n.toLocaleString("en-US");
const dec=(n:number)=>n.toFixed(5);
const delta=(n:number)=> (n>0?"+":"")+dec(n);
const ci=(v:{delta:number;ci95:[number,number]})=>`${delta(v.delta)} <small>[${v.ci95.map(delta).join(", ")}]</small>`;
const pct=(n:number)=>(100*n).toFixed(1)+"%";
const stat=(label:string,value:string,detail:string)=>`<div class="stat"><span>${label}</span><strong>${value}</strong><small>${detail}</small></div>`;
const labels={itemcf:"Item-to-item",aggregate:"Pairwise · aggregate only",unordered:"Pairwise · unordered history",ordered:"Pairwise · ordered history",router:"Frozen router"} as const;

export function sequenceView(r:Report,replay?:ReturnType<typeof parseHttpReplay>):string {
  const t=r.test, p=t.paired, timing=r.timing.policies;
  const orderVerdict=p.ordered_minus_unordered.ci95[0]>0?"Ordering the recent clicks improved quality."
    :p.ordered_minus_unordered.ci95[1]<0?"The order-free model ranked better.":"Click order did not show a clear advantage.";
  const outcome=(["itemcf","aggregate","unordered","ordered","router"] as const).map(k=>{
    const time=k==="itemcf"||k==="ordered"||k==="router"?timing[k]:null;
    return `<tr><td>${labels[k]}</td><td>${dec(t.ndcg20[k])}</td><td>${time?time.p50_ms.toFixed(3):"Not timed"}</td><td>${time?time.p95_ms.toFixed(3):"Not timed"}</td></tr>`;
  }).join("");
  const bands=historyBands.map(g=>{
    const b=t.history_bands[g];
    return `<tr><td>${g}</td><td>${num(b.scored)}</td><td>${r.frozen_rule[g].use_ordered?"Ordered":"Item-to-item"}</td><td>${ci(b.paired.ordered_minus_itemcf)}</td><td>${ci(b.paired.ordered_minus_unordered)}</td></tr>`;
  }).join("");
  return `<div class="intro"><div><p class="eyebrow">Follow-up experiment / sequence ranking</p><h1>Does click order help?</h1>
  <p>Rerank the same ${r.config.candidate_budget} candidates using a viewer’s last ${r.config.max_history} positive interactions. Compare the ordered sequence with an order-free version before attributing a gain to recency.</p></div></div>
  <div class="stats">${stat("Held-out requests",num(t.requests),"Identical candidates per viewer")}${stat("Training pairs",num(r.training.pairs),"Retrieved positive vs. sampled alternative")}${stat("Candidate recall",pct(t.mean_recall_at_100),"Mean recall@100 across scored viewers")}</div>
  <div class="split"><section class="panel"><h2>Same retrieval, different ranking</h2><p class="sub">NDCG@20 averages over ${num(t.scored)} users with an eligible positive. Latency covers ${num(r.timing.requests_per_policy)} warm local requests per timed policy, including retrieval.</p>
  <div class="table-wrap"><table aria-label="Sequence experiment results"><thead><tr><th>Policy</th><th>NDCG@20</th><th>p50 (ms)</th><th>p95 (ms)</th></tr></thead><tbody>${outcome}</tbody></table></div></section>
  <aside class="decision"><div><span class="tag">Order ablation</span><h2>${orderVerdict}</h2><p>Ordered minus unordered: ${delta(p.ordered_minus_unordered.delta)} NDCG@20. The paired 95% interval is ${p.ordered_minus_unordered.ci95.map(delta).join(" to ")}.</p></div><div class="route-summary"><strong>${pct(t.routed_requests/t.requests)}</strong><span>of held-out requests used the ordered model under the frozen router.</span></div></aside></div>
  <section class="panel space"><h2>Where does history help?</h2><p class="sub">Bands count distinct prior positives; the sequence keeps repeats. Values are absolute NDCG@20 differences with paired 95% user-bootstrap intervals, not CTR changes. Band intervals are exploratory.</p>
  <div class="table-wrap"><table aria-label="Sequence gains by history"><thead><tr><th>Prior positives</th><th>Scored</th><th>Validation choice</th><th>Ordered − ItemCF</th><th>Ordered − unordered</th></tr></thead><tbody>${bands}</tbody></table></div></section>
  <div class="two"><section class="panel"><h2>Retrieval sets a ceiling</h2><p class="sub">Even perfect ordering of these candidates could only reach <strong>${dec(t.oracle_ndcg20)}</strong> NDCG@20. The oracle uses held-out relevance and cannot be served.</p></section>
  <section class="panel"><h2>Replay and evidence</h2><p class="sub">${num(r.reload.exact_lists)} of ${num(r.reload.users*r.reload.policies)} lists matched after reloading the model. ${replay?`All ${num(replay.exact_responses)} local HTTP responses matched direct inference across three policies. Router p95: ${replay.latency.router.p95_ms.toFixed(2)} ms, with a single serial client.`:"HTTP replay evidence is unavailable."} Only aggregates are published.</p><a class="resource" href="./reports/sequence-study.json" download>Download sequence experiment JSON</a>${replay?'<a class="resource" href="./reports/sequence-http.json" download>Download HTTP replay JSON</a>':""}</section></div>
  <p class="note">Follow-up on a previously inspected chronological holdout, one fitted seed, ordinary exposure only. The original five-feature MLP used a different training objective; use the matched controls above to interpret this study. No live traffic was measured.</p>`;
}
