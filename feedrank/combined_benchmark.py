"""Evaluate combined policies on matching users and candidate budgets; publish aggregates only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import ARCHIVE_SHA256, digest, environment, logs_from
from .combined import BUDGET, MMR, PROFILES, TOP, Pipeline
from .combined_retrieval import REVISION
from .experiment import sample_users
from .feeds import dcg20,histories,periods,read_standard,truth_for
from .sequence_benchmark import paired


def evaluate(pipeline,users,truth):
    pools_h={n:hashlib.sha256() for n in ("itemcf","tower","hybrid")}
    scores={n:[] for n in PROFILES}
    diversity={n:[] for n in PROFILES}
    recall={n:[] for n in pools_h}
    distinct={n:set() for n in PROFILES}
    wins,lost=[],[]
    for u in users:
        u=int(u)
        pools,lists=pipeline.lists(u)
        seen={int(pipeline.ctx.index.items[i]) for i in pipeline.ctx.index.state(u)[0]}
        for p,ids in pools.items():
            if len(ids)!=min(BUDGET,len(pipeline.ctx.index.items)-len(seen)) or len(set(ids))!=len(ids) or seen.intersection(ids):
                raise ValueError("retrieval contract violated")
            pools_h[p].update(np.asarray([u,len(ids),*ids],dtype="<i8").tobytes())
        target=truth[u]
        if target:
            for p,ids in pools.items():
                recall[p].append(len(target.intersection(ids))/len(target))
            added=(set(pools["hybrid"])-set(pools["itemcf"])) & target
            dropped=(set(pools["itemcf"])-set(pools["hybrid"])) & target
            wins.append(len(added)); lost.append(len(dropped))
        for p,ids in lists.items():
            pool=pools[p if p in pools else "hybrid"]
            if len(ids)!=min(TOP,len(pool)) or len(set(ids))!=len(ids) or set(ids)-set(pool):
                raise ValueError("ranker returned an item outside its pool")
            distinct[p].update(ids)
            if target:
                scores[p].append(dcg20(ids,target))
            if ids:
                _,tags,_,known=pipeline.metadata.similarities(ids)
                valid=np.triu(known[:,None]&known[None,:],k=1)
                if np.any(valid):
                    diversity[p].append(float((1-tags[valid]).mean()))
    if not scores["itemcf"]:
        raise ValueError("no scored users")
    doc={"requests":len(users),"scored":len(scores["itemcf"]),
         "candidate_sha256":{p:h.hexdigest() for p,h in pools_h.items()},
         "recall_at_100":{p:float(np.mean(x)) for p,x in recall.items()},
         "recovered_vs_itemcf":{"additional_positive_pairs":sum(wins),"displaced_positive_pairs":sum(lost),
                               "users_with_additional_positives":sum(v>0 for v in wins)},
         "policies":{p:{"ndcg20":float(np.mean(scores[p])),
             "tag_diversity":float(np.mean(diversity[p])) if diversity[p] else None,
             "tag_evaluable_requests":len(diversity[p]),"unique_top20_items":len(distinct[p])} for p in PROFILES}}
    return doc,{p:np.asarray(x) for p,x in scores.items()}


def execute(archive,tower,sequence,sequence_report,output,limit=3000):
    if output.exists() or limit<1:
        raise ValueError("provide a fresh output path and positive sample size")
    start=datetime.now(timezone.utc).isoformat()
    with threadpool_limits(limits=1),TemporaryDirectory() as tmp:
        engine=Pipeline(archive,tower,sequence,sequence_report)
        logs_from(archive,Path(tmp))
        train,val,test,_=periods(*read_standard(tmp))
        catalog,seen=set(train.video_id.unique()),histories(train)
        v=truth_for(val,catalog,seen)
        print("Evaluating validation and freezing the quality-only policy",flush=True)
        valid,_=evaluate(engine,sample_users(v,limit,2029),v)
        choice=max(PROFILES,key=lambda p:valid["policies"][p]["ndcg20"])
        t=truth_for(test,catalog,seen)
        print("Scoring fixed profiles on a shared test cohort",flush=True)
        held,arrays=evaluate(engine,sample_users(t,limit,2030),t)
        for p in PROFILES:
            held["policies"][p]["minus_itemcf"]=paired(arrays[p]-arrays["itemcf"],73)
        held["diversity_stage_minus_same_sequence"]=paired(arrays["hybrid_sequence_diverse"]-arrays["hybrid_sequence"],73)
    root=Path(__file__).resolve().parents[1]
    doc={"dataset":"KuaiRand-Pure","archive_sha256":ARCHIVE_SHA256,"upstream_commit":REVISION,
         "started_utc":start,"finished_utc":datetime.now(timezone.utc).isoformat(),
         "environment":environment(),"tower_training":engine.fit,"faiss":engine.search.get_index_stats(),
         "sequence_snapshot_sha256":digest(sequence),"tower_snapshot_sha256":digest(tower),
         "source_sha256":{p:digest(root/p) for p in ("feedrank/combined.py","feedrank/combined_benchmark.py","feedrank/combined_retrieval.py")},
         "sample":{"request_limit_per_split":limit,"validation_seed":2029,"test_seed":2030},
         "protocol":{"budget":BUDGET,"k":TOP,"mmr_strength":MMR,"fusion":"1:1 itemcf first, stable deduplication",
                     "history_ranker":"frozen model trained on ItemCF candidates; not retrained on the mixture",
                     "decision":"highest validation NDCG@20; ties use earlier listed profile; no test tuning"},
         "validation":valid,"selected_on_validation":choice,"test":held}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:
        f.write(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    return doc


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","tower","sequence","sequence_report","output"):
        p.add_argument(arg,type=Path)
    p.add_argument("--users",type=int,default=3000)
    a=p.parse_args()
    print(execute(a.archive,a.tower,a.sequence,a.sequence_report,a.output,a.users)["selected_on_validation"])
