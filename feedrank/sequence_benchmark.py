"""Controlled sequence experiment: train once, freeze validation decisions, then score test."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import numpy as np
from threadpoolctl import threadpool_limits
from .benchmark import ARCHIVE_SHA256, SOURCE, digest, environment, logs_from
from .experiment import BANDS, band, sample_users
from .feeds import STANDARD, cut, dcg20, histories, periods, read_standard, truth_for
from .sequence import (BATCH, BUDGET, DIM, EPOCHS, HIDDEN, MODES, NEGATIVES, WINDOW,
                       PairNet, SequenceContext, ablate, rerank, training_pairs)

SEED, SUPPORT, MARGIN = 73, 40, .002
POLICIES = ("itemcf", *MODES)


def evaluate(ctx, nets, users, targets):
    rows, groups, all_groups, recalls, ceilings = [], [], [], [], []
    fingerprint = hashlib.sha256()
    for uid in users:
        idx, strength = ctx.index.candidates(uid, BUDGET)
        ids = ctx.index.items[idx]
        group = band(len(ctx.index.state(uid)[0]))
        all_groups.append(group)
        fingerprint.update(np.asarray([uid,len(ids),*ids],dtype="<i8").tobytes())
        rel = targets[uid]
        if not rel:
            continue
        x = ctx.features(uid, idx, strength)
        orders = [ids[:20]]
        for mode in MODES:
            scores = nets[mode].scores(ablate(x, mode))
            orders.append(ids[np.argsort(-scores, kind="stable")[:20]])
        rows.append([dcg20(r, rel) for r in orders])
        groups.append(group)
        retrieved = [v for v in ids if v in rel]
        recalls.append(len(retrieved)/len(rel))
        ceilings.append(dcg20(retrieved[:20], rel))
    if not rows:
        raise ValueError("no scored users")
    return (np.array(rows), np.array(groups), np.array(all_groups), {
        "requests":len(users), "scored":len(rows), "candidate_sha256":fingerprint.hexdigest(),
        "mean_recall_at_100":float(np.mean(recalls)), "oracle_ndcg20":float(np.mean(ceilings))})


def choose(validation, groups):
    rules = {}
    for g in BANDS:
        d = validation[groups == g, -1] - validation[groups == g, 0]
        delta = float(d.mean()) if len(d) else None
        rules[g] = {"users":len(d), "ordered_minus_itemcf":delta,
                    "use_ordered":len(d) >= SUPPORT and delta > MARGIN}
    return rules


def paired(delta, seed):
    if not len(delta):
        return None
    rng = np.random.default_rng(seed)
    means = [rng.choice(delta, len(delta)).mean() for _ in range(1000)]
    return {"delta":float(delta.mean()), "ci95":np.quantile(means,[.025,.975]).tolist()}


def quality(rows, groups, all_groups, rule):
    flags = {g:v["use_ordered"] for g,v in rule.items()}
    routed = np.where([flags[g] for g in groups],rows[:,-1],rows[:,0])
    series = {k:rows[:,i] for i,k in enumerate(POLICIES)} | {"router":routed}
    def compare(mask):
        return {a+"_minus_"+b:paired((series[a]-series[b])[mask],SEED+11)
                for a,b in (("ordered","itemcf"),("ordered","unordered"),("ordered","aggregate"),("router","itemcf"))}
    return {"ndcg20":{k:float(v.mean()) for k,v in series.items()},
            "paired":compare(np.ones(len(rows),dtype=bool)),
            "routed_requests":sum(bool(flags[g]) for g in all_groups),
            "history_bands":{g:{"requests":int((all_groups==g).sum()),"scored":int((groups==g).sum()),
                                "paired":compare(groups==g)} for g in BANDS}}


def local_latency(ctx, net, users, rule):
    # Sample before looking at labels. Start each clock before routing/retrieval.
    rng = np.random.default_rng(SEED+8)
    modes = ["itemcf","ordered","router"]
    times = {p:[] for p in modes}
    def request(uid, mode):
        seq = mode == "ordered" or (mode == "router" and rule[band(len(ctx.index.state(uid)[0]))]["use_ordered"])
        idx, strength = ctx.index.candidates(uid,BUDGET)
        top = rerank(ctx,uid,idx,strength,net) if seq else idx[:20]
        return ctx.index.items[top].tolist()
    for uid in users[:16]:
        for p in modes:
            request(uid,p)
    for uid in users:
        for p in rng.permutation(modes):
            start = perf_counter_ns()
            request(uid,p)
            times[p].append((perf_counter_ns()-start)/1e6)
    return {"requests_per_policy":len(users), "boundary":"warm single-thread in-process; includes retrieval and ranking; no HTTP",
            "policies":{p:dict(zip(("p50_ms","p95_ms"),map(float,np.percentile(t,[50,95])))) for p,t in times.items()}}


def run(log_dir, bundle_path=None):
    train, val, test, removed = periods(*read_standard(log_dir))
    prefix, labels = cut(train,.65)
    print("Training: constructing chronological features and candidate pairs",flush=True)
    with threadpool_limits(limits=1):
        earlier = SequenceContext(prefix, SEED)
        x, n, fit_counts = training_pairs(earlier,truth_for(labels,set(earlier.index.items),histories(prefix)),SEED)
        fit_counts.update(pairs=len(x),feature_rows=len(prefix),label_period_rows=len(labels))
        nets = {mode:PairNet.fit(ablate(x,mode),ablate(n,mode),SEED) for mode in MODES}
        del earlier,x,n
        ctx = SequenceContext(train, SEED)
        seen, catalog = histories(train), set(ctx.index.items)
        print("Validation: fitting the history-band gate",flush=True)
        vt = truth_for(val,catalog,seen)
        vr,vg,va,validation = evaluate(ctx,nets,sample_users(vt,None,SEED),vt)
        rule = choose(vr,vg)
        validation["ndcg20"] = {p:float(vr[:,i].mean()) for i,p in enumerate(POLICIES)}
        print("Test: scoring frozen models and computing paired intervals",flush=True)
        tt = truth_for(test,catalog,seen)
        users = sample_users(tt,None,SEED+1)
        tr,tg,ta,te = evaluate(ctx,nets,users,tt)
        te.update(quality(tr,tg,ta,rule))
        timing = local_latency(ctx,nets["ordered"],users[:2048],rule)
        replay = None
        if bundle_path is not None:
            from .sequence_serving import export_verified
            replay = export_verified(bundle_path,ctx,nets["ordered"],rule,users[:64])
    return {"config":{"seed":SEED,"max_history":WINDOW,"embedding_dim":DIM,"candidate_budget":BUDGET,
                      "hidden_units":HIDDEN,"epochs":EPOCHS,"batch_size":BATCH,"negatives_per_positive":NEGATIVES,
                      "support":SUPPORT,"margin":MARGIN,"bootstrap_samples":1000},
            "training":fit_counts,"split":{"overlapping_rows_removed":removed,"train_rows":len(train),
              "feature_prefix_end_ms":int(prefix.time_ms.max()),"label_period_start_ms":int(labels.time_ms.min()),
              "train_end_ms":int(train.time_ms.max()),"validation_start_ms":int(val.time_ms.min()),
              "validation_end_ms":int(val.time_ms.max()),"test_start_ms":int(test.time_ms.min())},
            "validation":validation,"frozen_rule":rule,"test":te,"timing":timing,"reload":replay}


def execute(archive, output, bundle=None):
    if output.exists() or (bundle is not None and bundle.exists()):
        raise FileExistsError("choose new output paths")
    start = datetime.now(timezone.utc).isoformat()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        logs_from(archive, root)
        hashes = {name:digest(root/name) for name in STANDARD}
        measured = run(root,bundle)
    repo = Path(__file__).resolve().parents[1]
    sources = [f"feedrank/{p}.py" for p in ("sequence","sequence_benchmark","sequence_serving","models","feeds","experiment","benchmark","inference")]
    doc = {"dataset":"KuaiRand-Pure","archive_sha256":ARCHIVE_SHA256,"dataset_source":SOURCE,
           "started_utc":start,"finished_utc":datetime.now(timezone.utc).isoformat(),
           "environment":environment(),"input_sha256":hashes,
           "source_sha256":{p:digest(repo/p) for p in [*sources,"requirements.txt"]},**measured}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as stream:
        stream.write(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--bundle",type=Path,help="optional local-only serving snapshot")
    args=cli.parse_args()
    print(json.dumps(execute(args.archive,args.output,args.bundle)["test"]["ndcg20"],indent=2))
