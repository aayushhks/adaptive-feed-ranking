/** Decode only the aggregate fields displayed by the dashboard. Extra report fields are retained in the JSON download. */
type Decoder<T> = (input: unknown, path: string) => T;
type Shape = Record<string, Decoder<unknown>>;
type Parsed<S extends Shape> = { [K in keyof S]: ReturnType<S[K]> };

function invalid(path: string, expected: string): never {
  throw new Error(`Invalid or incomplete report at ${path}: expected ${expected}`);
}
function isObject(input: unknown): input is Record<string, unknown> {
  return typeof input === "object" && input !== null && !Array.isArray(input);
}
function object<S extends Shape>(shape: S): Decoder<Parsed<S>> {
  return (input, path) => {
    if (!isObject(input)) return invalid(path, "an object");
    // Each declared key is decoded below before this mapped object leaves the boundary.
    return Object.fromEntries(Object.entries(shape).map(([key, decode]) =>
      [key, decode(input[key], `${path}.${key}`)])) as Parsed<S>;
  };
}
const finite: Decoder<number> = (v, p) =>
  typeof v === "number" && Number.isFinite(v) ? v : invalid(p, "a finite number");
const count: Decoder<number> = (v, p) =>
  typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? v : invalid(p, "a non-negative integer");
const string: Decoder<string> = (v, p) => typeof v === "string" && v.length > 0 ? v : invalid(p, "text");
const bool: Decoder<boolean> = (v, p) => typeof v === "boolean" ? v : invalid(p, "a boolean");
const hash: Decoder<string> = (v, p) => typeof v === "string" && /^[a-f0-9]{64}$/.test(v) ? v : invalid(p, "a SHA-256 hex digest");
const timestamp: Decoder<string> = (v, p) => typeof v === "string" && Number.isFinite(Date.parse(v)) ? v : invalid(p, "a timestamp");
const interval: Decoder<[number, number]> = (v, p) => {
  if (!Array.isArray(v) || v.length !== 2) return invalid(p, "an interval with two endpoints");
  const low = finite(v[0], p), high = finite(v[1], p);
  return low <= high ? [low, high] : invalid(p, "ordered interval endpoints");
};
export const historyBands = ["0", "1-4", "5-19", "20+"] as const;
function byBand<T>(value: Decoder<T>) {
  return object({"0": value, "1-4": value, "5-19": value, "20+": value});
}
const scores = object({ndcg20: finite, p50_ms: finite, p95_ms: finite});
const difference = object({delta_ndcg20: finite, paired_user_ci95: interval});
const bench = object({
  archive_sha256: hash, finished_utc: timestamp, dataset: string,
  environment: object({cpu: string, python: string, os: string, numerical_threads: count}),
  popularity: object({test: object({ndcg20: finite})}),
  comparison: object({
    train_impressions: count, neural_training_impressions: count, min_validation_users: count,
    ndcg_margin: finite, budget: count, overlap_removed: count, seed: count,
    selected_rule: byBand(object({n: count, validation_delta: finite, use_neural: bool})),
    test: object({
      requests_per_policy: count, scored_users: count, adaptive_neural_requests: count,
      metrics: object({itemcf: scores, neural: scores, adaptive: scores}),
      adaptive_minus: object({itemcf: difference, neural: difference}),
      by_history: byBand(object({requests: count, scored: count, adaptive_minus_itemcf: finite})),
    }),
  }),
});
const reload = object({dataset_sha256: hash, exact_ranked_lists: count, parity_users: count, profiles_per_user: count});
export const parseBenchmark = (input: unknown) => bench(input, "benchmark");
export const parseReload = (input: unknown) => reload(input, "reload");

const contrast = object({delta:finite,ci95:interval});
const contrasts = object({ordered_minus_itemcf:contrast, ordered_minus_unordered:contrast,
  ordered_minus_aggregate:contrast, router_minus_itemcf:contrast});
const latency = object({p50_ms:finite,p95_ms:finite});
const seq = object({
  archive_sha256:hash, finished_utc:timestamp,
  config:object({max_history:count, embedding_dim:count, candidate_budget:count, margin:finite, support:count}),
  training:object({pairs:count,users_with_pairs:count}),
  frozen_rule:byBand(object({use_ordered:bool})),
  test:object({requests:count,scored:count,routed_requests:count,mean_recall_at_100:finite,oracle_ndcg20:finite,
    ndcg20:object({itemcf:finite,aggregate:finite,unordered:finite,ordered:finite,router:finite}),paired:contrasts,
    history_bands:byBand(object({requests:count,scored:count,paired:contrasts}))}),
  timing:object({requests_per_policy:count,policies:object({itemcf:latency,ordered:latency,router:latency})}),
  reload:object({users:count,policies:count,exact_lists:count,sha256:hash}),
});
export function parseSequence(input:unknown, expectedHash:string) {
  const report=seq(input,"sequence");
  if(report.archive_sha256!==expectedHash) throw new Error("Sequence report references a different dataset.");
  return report;
}
const replay = object({archive_sha256:hash,snapshot_sha256:hash,exact_responses:count,requests_per_policy:count,
  known_users:count,unknown_users:count,latency:object({router:latency,ordered:latency,itemcf:latency})});
export function parseHttpReplay(input:unknown, sequence:ReturnType<typeof parseSequence>) {
  const r=replay(input,"httpReplay");
  if(r.archive_sha256!==sequence.archive_sha256 || r.snapshot_sha256!==sequence.reload.sha256)
    throw new Error("HTTP replay references a different snapshot or dataset.");
  if(r.requests_per_policy!==r.known_users+r.unknown_users || r.exact_responses!==r.requests_per_policy*3)
    throw new Error("HTTP replay counts do not reconcile.");
  return r;
}
const feedPolicy=object({ndcg20:finite,tag_diversity:finite,unique_top20_items:count});
const combined=object({archive_sha256:hash,sequence_snapshot_sha256:hash,selected_on_validation:string,
  test:object({requests:count,scored:count,recall_at_100:object({itemcf:finite,tower:finite,hybrid:finite}),
    recovered_vs_itemcf:object({additional_positive_pairs:count,displaced_positive_pairs:count}),
    policies:object({itemcf:feedPolicy,tower:feedPolicy,hybrid:feedPolicy,hybrid_sequence:feedPolicy,hybrid_sequence_diverse:feedPolicy})})});
export function parseCombined(input:unknown, expectedHash:string) {
  const r=combined(input,"combined");
  if(r.archive_sha256!==expectedHash||!Object.hasOwn(r.test.policies,r.selected_on_validation)) throw new Error("Incompatible combined study.");
  return r;
}
