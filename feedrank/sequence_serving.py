"""Reload the new sequence ranker and run individual recommendations without retraining."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from threadpoolctl import threadpool_limits
from .benchmark import digest
from .experiment import BANDS, band
from .inference import index_arrays, index_from_arrays
from .sequence import BUDGET, PairNet, SequenceContext, rerank


def load_bundle(path):
    with np.load(path, allow_pickle=False) as a:
        if a["format"].item() != "feedrank-sequence-1":
            raise ValueError("unsupported sequence snapshot")
        ctx = SequenceContext.__new__(SequenceContext)
        ctx.index, ctx.vectors, ctx.recent = index_from_arrays(a), a["vectors"], a["recent"]
        net = PairNet(**{k:a[k] for k in ("mean","scale","w","b","v")})
        return ctx,net,dict(zip(BANDS,a["flags"].tolist(),strict=True)),a["budget"].item()


def recommend(bundle, uid, policy="router"):
    if policy not in ("router","ordered","itemcf"):
        raise ValueError("unknown serving policy")
    ctx, net, flags, budget = bundle
    idx = ctx.index
    group = band(len(idx.state(uid)[0]))
    use = policy == "ordered" or (policy == "router" and flags[group])
    pool, strength = idx.candidates(uid,budget)
    top = rerank(ctx,uid,pool,strength,net) if use else pool[:20]
    return {"history_band":group,"selected":"ordered" if use else "itemcf","videos":idx.items[top].tolist()}


def export_verified(path,ctx,net,rule,users):
    path.parent.mkdir(parents=True,exist_ok=True)
    flags = {g:rule[g]["use_ordered"] for g in BANDS}
    original = ctx,net,flags,BUDGET
    known = [int(u) for u in users if u in ctx.index.uid]
    probes = known + [int(max(ctx.index.uid))+1]
    with TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp)/"sequence.npz"
        with draft.open("xb") as f:
            np.savez_compressed(f,format="feedrank-sequence-1",budget=BUDGET,**index_arrays(ctx.index),
                                vectors=ctx.vectors,recent=ctx.recent,**vars(net),flags=[flags[g] for g in BANDS])
        restored = load_bundle(draft)
        for u in probes:
            for policy in ("router","ordered","itemcf"):
                if recommend(original,u,policy) != recommend(restored,u,policy):
                    raise ValueError("sequence model reload changed recommendations")
        os.link(draft,path)
    return {"users":len(probes),"known_users":len(known),"unknown_users":1,"policies":3,
            "exact_lists":len(probes)*3,"sha256":digest(path),"size_bytes":path.stat().st_size}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot",type=Path)
    cli.add_argument("--user",type=int,required=True)
    cli.add_argument("--policy",choices=("router","ordered","itemcf"),default="router")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(recommend(load_bundle(args.snapshot),args.user,args.policy)))
