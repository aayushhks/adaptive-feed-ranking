import type {parseCombined} from "./schema.js";
const names={itemcf:"Item-to-item",tower:"Two-tower / FAISS",hybrid:"Interleaved sources",hybrid_sequence:"Interleaved + recent clicks",hybrid_sequence_diverse:"Interleaved + recent clicks + diversity"} as const;
const keys=Object.keys(names) as (keyof typeof names)[];
const num=(n:number)=>n.toLocaleString("en-US");
export function combinedView(r:ReturnType<typeof parseCombined>):string {
  const t=r.test, changes=t.recovered_vs_itemcf;
  const rows=keys.map(k=>{
    const p=t.policies[k], rec=t.recall_at_100[k==="itemcf"||k==="tower"?k:"hybrid"];
    return `<tr><td>${names[k]}</td><td>${(100*rec).toFixed(2)}%</td><td>${p.ndcg20.toFixed(5)}</td><td>${p.tag_diversity.toFixed(4)}</td></tr>`;
  }).join("");
  return `<div class="intro"><div><p class="eyebrow">Combined experiment / full feed</p><h1>What belongs in the first 20 slots?</h1><p>Two sources find videos. A recent-click model orders them. An optional final pass avoids repeating similar creators and tags. Each stage has to justify its place.</p></div></div>
  <div class="stats"><div class="stat"><span>Held-out requests</span><strong>${num(t.requests)}</strong><small>${num(t.scored)} viewers scored for click relevance</small></div><div class="stat"><span>New relevant pairs found</span><strong>${num(changes.additional_positive_pairs)}</strong><small>Hybrid shortlist versus item-to-item</small></div><div class="stat"><span>Relevant pairs displaced</span><strong>${num(changes.displaced_positive_pairs)}</strong><small>The cost of sharing the same 100 slots</small></div></div>
  <section class="panel"><h2>Retrieval, ranking and variety</h2><p class="sub">Recall measures what made the shortlist. NDCG@20 measures whether clicked videos reached the top. Tag diversity measures how different the recommended topics were, not whether viewers preferred them.</p><div class="table-wrap"><table aria-label="Combined quality and diversity"><thead><tr><th>Policy</th><th>Recall@100</th><th>NDCG@20</th><th>Tag diversity@20</th></tr></thead><tbody>${rows}</tbody></table></div></section>
  <div class="two"><section class="panel"><h2>What would we serve?</h2><p>Validation selected <strong>${names[r.selected_on_validation as keyof typeof names]}</strong> for click relevance. You can run all five profiles through the local service. No live traffic was used.</p><a class="resource" href="./reports/combined-http.json">See offline-to-HTTP replay</a></section>
  <section class="panel"><h2>Beyond clicks</h2><p>A separate test trained a model to predict clicks, likes, and long views. Its probability estimates were checked on both ordinary and randomized impressions.</p><a class="resource" href="./reports/combined-outcomes.json">See multi-task and calibration results</a></section></div>
  <p class="note"><a href="./reports/combined.json">Full measured report</a></p>`;
}
