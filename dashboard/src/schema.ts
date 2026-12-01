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
