"""Compare three frozen feed policies on the same held-out users."""
import argparse
import hashlib
import json
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits
from .feeds import STANDARD, dcg20, histories, periods, read_standard, truth_for
from .models import ItemIndex, fit_neural


PROFILES = ("itemcf", "neural", "adaptive")
BANDS = ("0", "1-4", "5-19", "20+")


def band(n):
    return BANDS[0 if n == 0 else 1 if n < 5 else 2 if n < 20 else 3]


def sample_users(truth, limit, seed):
    users = np.array(sorted(truth), dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    return users[:limit]


def learn_rule(index, net, users, truth, budget, support, margin):
    gains = {g: [] for g in BANDS}
    for u in users:
        rel = truth[u]
        if not rel:
            continue
        cf = dcg20(index.rank(u, budget), rel)
        neural = dcg20(index.rank(u, budget, net), rel)
        gains[band(len(index.state(u)[0]))].append(neural-cf)
    rule = {}
    for g, vals in gains.items():
        delta = float(np.mean(vals)) if vals else None
        rule[g] = {"n": len(vals), "validation_delta": delta,
                   "use_neural": len(vals) >= support and delta is not None and delta > margin}
    return rule


def score_test(index, net, users, truth, budget, rule, seed):
    # Each request includes routing (if used), retrieval and scoring, without HTTP.
    # Interleave policies to avoid giving one policy all early/warm requests.
    rng = np.random.default_rng(seed)
    scores, times = {p: [] for p in PROFILES}, {p: [] for p in PROFILES}
    subgroup = {g: {"requests": 0, "scored": 0, "delta_sum": 0.} for g in BANDS}
    neural_routes = 0
    def request(u, p):
        use_nn = p == "neural" or (p == "adaptive" and rule[band(len(index.state(u)[0]))]["use_neural"])
        return index.rank(u, budget, net if use_nn else None)
    for u in users[:10]:
        for p in PROFILES:
            request(u, p)
    for u in users:
        group = band(len(index.state(u)[0]))
        subgroup[group]["requests"] += 1
        neural_routes += int(rule[group]["use_neural"])
        for p in rng.permutation(PROFILES):
            t0 = perf_counter_ns()
            top = request(u, p)
            times[p].append((perf_counter_ns()-t0)/1e6)
            if truth[u]:
                scores[p].append(dcg20(top, truth[u]))
        if truth[u]:
            subgroup[group]["scored"] += 1
            subgroup[group]["delta_sum"] += scores["adaptive"][-1]-scores["itemcf"][-1]
    for summary in subgroup.values():
        delta = summary.pop("delta_sum")
        summary["adaptive_minus_itemcf"] = delta/summary["scored"] if summary["scored"] else None
    metrics = {p: {"ndcg20": float(np.mean(scores[p])) if scores[p] else None,
                   "p50_ms": float(np.median(times[p])), "p95_ms": float(np.percentile(times[p], 95))}
               for p in PROFILES}
    diffs = {}
    for fixed in ("neural", "itemcf"):
        d = np.asarray(scores["adaptive"]) - np.asarray(scores[fixed])
        if len(d):
            boot = [np.mean(rng.choice(d, len(d))) for _ in range(1000)]
            diffs[fixed] = {"delta_ndcg20": float(d.mean()), "paired_user_ci95": np.quantile(boot,[.025,.975]).tolist()}
        else:
            diffs[fixed] = None
    return {"requests_per_policy": len(users), "scored_users": len(scores["itemcf"]),
            "adaptive_neural_requests": neural_routes, "metrics": metrics, "adaptive_minus": diffs,
            "by_history": subgroup}


def run(root, limit=1000, budget=100, support=40, seed=73):
    if (limit is not None and limit < 1) or budget < 20 or support < 1:
        raise ValueError("users and support must be positive; candidate budget must be at least 20")
    train, val, test, removed = periods(*read_standard(root))
    with threadpool_limits(limits=1):
        net, training_labels = fit_neural(train, seed=seed)
        index = ItemIndex(train)
        catalog, seen = set(index.items), histories(train)
        vt = truth_for(val, catalog, seen)
        rule = learn_rule(index, net, sample_users(vt,limit,seed), vt, budget, support, .002)
        # The routing policy is fixed before consulting test outcomes.
        tt = truth_for(test, catalog, seen)
        result = score_test(index, net, sample_users(tt,limit,seed+1), tt, budget, rule, seed+2)
    from pathlib import Path
    hashes = {}
    for name in STANDARD:
        with next(Path(root).rglob(name)).open("rb") as source:
            hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return {"seed":seed, "budget":budget, "min_validation_users":support, "ndcg_margin":.002,
            "input_sha256":hashes, "overlap_removed":removed, "train_impressions":len(train),
            "neural_training_impressions":training_labels, "selected_rule":rule, "test":result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_dir")
    p.add_argument("--users", type=int, default=1000, help="maximum users per held-out period")
    p.add_argument("--budget", type=int, default=100)
    args = p.parse_args()
    print(json.dumps(run(args.data_dir,args.users,args.budget), indent=2, allow_nan=False))
