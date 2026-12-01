// One adapter for both visual and tabular views. No benchmark values live here.
export const policies = [
  ["popularity", "Popularity", "Nonpersonalized control"],
  ["itemcf", "Item-to-item", "Collaborative filtering"],
  ["neural", "Neural reranker", "Five-feature MLP"],
  ["adaptive", "Adaptive router", "Validation-selected policy"],
];
export const metrics = {
  ndcg20: {label: "NDCG@20", unit: "NDCG@20", hint: "Higher is better", digits: 5},
  p50_ms: {label: "p50 latency", unit: "ms", hint: "Lower is better", digits: 3},
  p95_ms: {label: "p95 latency", unit: "ms", hint: "Lower is better", digits: 3},
};
export function model(report, reload) {
  if (report.archive_sha256 !== reload.dataset_sha256) throw Error("The reports reference different datasets.");
  const c = report.comparison, t = c.test;
  const rows = policies.map(([id, name, kind]) => ({
    id, name, kind, ...(id === "popularity" ? {ndcg20: report.popularity.test.ndcg20, p50_ms: null, p95_ms: null} : t.metrics[id]),
  }));
  if (!rows.every(r => Number.isFinite(r.ndcg20) && (r.id === "popularity" || [r.p50_ms, r.p95_ms].every(Number.isFinite)))) throw Error("The report has incomplete policy metrics.");
  const [base, item] = rows;
  const bands = Object.entries(c.selected_rule).map(([name, rule]) => ({name, ...rule, ...t.by_history[name]}));
  return {report, reload, rows, bands, comparison: c, test: t,
    gain: (item.ndcg20 / base.ndcg20 - 1) * 100,
    parityTotal: reload.parity_users * reload.profiles_per_user};
}
export function axis(values) {
  const max = Math.max(...values.filter(Number.isFinite), Number.EPSILON);
  const scale = 10 ** Math.floor(Math.log10(max / 3));
  const step = ([1, 2, 2.5, 5, 10].find(n => n * scale >= max / 3) ?? 10) * scale;
  return {end: 3 * step, ticks: [0, step, 2 * step, 3 * step]};
}
