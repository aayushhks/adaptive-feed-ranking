"""Build a local inference snapshot, verify reload parity, and rank without retraining."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .benchmark import ARCHIVE_SHA256, digest, logs_from
from .experiment import BANDS, band, learn_rule, sample_users
from .feeds import histories, periods, read_standard, truth_for
from .models import ItemIndex, fit_neural


class FrozenMLP:
    def __init__(self, arrays):
        self.mean, self.scale = arrays["mean"], arrays["scale"]
        self.w0, self.b0 = arrays["w0"], arrays["b0"]
        self.w1, self.b1 = arrays["w1"], arrays["b1"]

    def predict_proba(self, features):
        x = (features-self.mean)/self.scale
        h = np.maximum(0, x @ self.w0 + self.b0)
        p = expit((h @ self.w1 + self.b1).reshape(-1))
        return np.column_stack((1-p,p))


def index_arrays(index):
    by_row = sorted(index.uid, key=index.uid.get)
    offsets = np.cumsum([0]+[len(ids) for ids,_ in index.near], dtype=np.int64)
    return dict(items=index.items, users=by_row,
                            prior=index.prior, clicks=index.clicks, ctr=index.ctr, user_ctr=index.user_ctr,
                            seen_ptr=index.history.indptr, seen_col=index.history.indices, near_ptr=offsets,
                            near_col=np.concatenate([v for v,_ in index.near]),
                            near_val=np.concatenate([w for _,w in index.near]))


def save_snapshot(path, index, net, rule, budget):
    scaler, mlp = net.steps[0][1], net.steps[1][1]
    if mlp.activation != "relu" or mlp.out_activation_ != "logistic" or list(mlp.classes_) != [0, 1] or len(mlp.coefs_) != 2:
        raise ValueError("export supports only this project's one-hidden-layer binary MLP")
    with path.open("xb") as f:
        np.savez_compressed(f, schema=1, budget=budget, **index_arrays(index),
                            mean=scaler.mean_, scale=scaler.scale_, w0=mlp.coefs_[0], w1=mlp.coefs_[1],
                            b0=mlp.intercepts_[0], b1=mlp.intercepts_[1],
                            neural_flags=[rule[g]["use_neural"] for g in BANDS])


def index_from_arrays(a):
    idx = ItemIndex.__new__(ItemIndex)
    idx.items, users = a["items"], a["users"]
    idx.uid, idx.vid = {u:i for i,u in enumerate(users)}, {v:i for i,v in enumerate(idx.items)}
    idx.prior, idx.clicks, idx.ctr, idx.user_ctr = a["prior"].item(), a["clicks"], a["ctr"], a["user_ctr"]
    ptr, cols = a["seen_ptr"], a["seen_col"]
    idx.history = csr_matrix((np.ones(len(cols), dtype=np.float32), cols, ptr), shape=(len(users),len(idx.items)))
    offsets, cols, vals = a["near_ptr"], a["near_col"], a["near_val"]
    idx.near = [(cols[l:r],vals[l:r]) for l,r in zip(offsets,offsets[1:])]
    return idx


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as a:
        if a["schema"].item() != 1:
            raise ValueError("unsupported snapshot schema")
        idx = index_from_arrays(a)
        flags = dict(zip(BANDS,a["neural_flags"].tolist(),strict=True))
        return idx, FrozenMLP(a), flags, a["budget"].item()


def recommend(bundle, uid, mode="adaptive"):
    idx, net, flags, budget = bundle
    if mode not in ("adaptive","neural","itemcf"):
        raise ValueError("unknown policy")
    group = band(len(idx.state(uid)[0]))
    neural = mode == "neural" or (mode == "adaptive" and flags[group])
    return {"user":int(uid),"history_band":group,"model":"neural" if neural else "itemcf",
            "videos":idx.rank(uid,budget,net if neural else None)}


def build(archive, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp, threadpool_limits(limits=1):
        root=Path(tmp)
        logs_from(archive, root)
        train,val,_,_ = periods(*read_standard(root))
        net,n=fit_neural(train)
        idx=ItemIndex(train)
        truth=truth_for(val,set(idx.items),histories(train))
        rule=learn_rule(idx,net,sample_users(truth,None,73),truth,100,40,.002)
        draft=root/"snapshot.npz"
        save_snapshot(draft,idx,net,rule,100)
        frozen=load_snapshot(draft)
        original=(idx,net,{g:rule[g]["use_neural"] for g in BANDS},100)
        cold=max(idx.uid)+1
        users=[int(u) for u in np.random.default_rng(73).choice(list(idx.uid),min(64,len(idx.uid)),replace=False)] + [int(cold)]
        for u in users:
            for mode in ("itemcf","neural","adaptive"):
                if recommend(original,u,mode) != recommend(frozen,u,mode):
                    raise ValueError(f"reload parity failed for {mode}")
        # Publish the whole verified file without replacing an existing snapshot.
        import os
        os.link(draft,out)
    return {"dataset_sha256":ARCHIVE_SHA256,"snapshot_sha256":digest(out),"size_bytes":out.stat().st_size,
            "neural_training_examples":n,"parity_users":len(users),"profiles_per_user":3,
            "exact_ranked_lists":len(users)*3,"included_unknown_user":True}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    subs=cli.add_subparsers(dest="command",required=True)
    cmd=subs.add_parser("build")
    cmd.add_argument("archive",type=Path)
    cmd.add_argument("out",type=Path)
    cmd=subs.add_parser("rank")
    cmd.add_argument("snapshot",type=Path)
    cmd.add_argument("--user",type=int,required=True)
    cmd.add_argument("--mode",choices=["adaptive","neural","itemcf"],default="adaptive")
    args=cli.parse_args()
    data=build(args.archive,args.out) if args.command=="build" else recommend(load_snapshot(args.snapshot),args.user,args.mode)
    print(json.dumps(data,indent=2))
