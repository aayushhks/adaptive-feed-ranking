// One adapter for both visual and tabular views. No benchmark values live here.
import {historyBands, parseBenchmark, parseReload} from "./schema.js";

export const policies = [
  ["popularity", "Popularity", "Nonpersonalized control"],
  ["itemcf", "Item-to-item", "Collaborative filtering"],
  ["neural", "Neural reranker", "Five-feature MLP"],
  ["adaptive", "Adaptive router", "Validation-selected policy"],
] as const;
export const metrics = {
  ndcg20: {label: "NDCG@20", unit: "NDCG@20", hint: "Higher is better", digits: 5},
  p50_ms: {label: "p50 latency", unit: "ms", hint: "Lower is better", digits: 3},
  p95_ms: {label: "p95 latency", unit: "ms", hint: "Lower is better", digits: 3},
};
export type Metric = keyof typeof metrics;
export type DashboardModel = ReturnType<typeof model>;

export function isMetric(key: string | undefined): key is Metric {
  return key !== undefined && Object.hasOwn(metrics, key);
}

export function model(rawReport: unknown, rawReload: unknown) {
  const report = parseBenchmark(rawReport), reload = parseReload(rawReload);
  if (report.archive_sha256 !== reload.dataset_sha256) throw Error("The reports reference different datasets.");
  const c = report.comparison, t = c.test;
  const rows = policies.map(([id, name, kind]) => ({
    id, name, kind, ...(id === "popularity" ? {ndcg20: report.popularity.test.ndcg20, p50_ms: null, p95_ms: null} : t.metrics[id]),
  }));
  const baseline = report.popularity.test.ndcg20;
  const bands = historyBands.map(name => ({name, ...c.selected_rule[name], ...t.by_history[name]}));
  return {report, reload, rows, bands, comparison: c, test: t,
    gain: baseline === 0 ? null : (t.metrics.itemcf.ndcg20 / baseline - 1) * 100,
    parityTotal: reload.parity_users * reload.profiles_per_user};
}
export function axis(values: ReadonlyArray<number | null>) {
  const max = Math.max(...values.filter((n): n is number => n !== null && Number.isFinite(n)), Number.EPSILON);
  const scale = 10 ** Math.floor(Math.log10(max / 3));
  const step = ([1, 2, 2.5, 5, 10].find(n => n * scale >= max / 3) ?? 10) * scale;
  return {end: 3 * step, ticks: [0, step, 2 * step, 3 * step]};
}
