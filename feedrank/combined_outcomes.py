"""Three-head DIN/MMoE: train, calibrate across exposure policies, and score the shared hybrid shortlist."""
import argparse
import json
from pathlib import Path
import tarfile
import numpy as np
import pandas as pd
from scipy.special import expit
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from threadpoolctl import threadpool_limits
from feedstack.models.din import DINMMoE
from feedstack.calibration import apply_calibrator,binary_metrics,fit_calibrator
from .benchmark import ARCHIVE_SHA256,digest
from .combined import Pipeline
from .combined_retrieval import REVISION
from .feeds import STANDARD,cut,periods,histories,truth_for,dcg20
from .experiment import sample_users

TASKS=("is_click","is_like","long_view")
WEIGHTS=np.array([.5,.2,.3])
RANDOM="log_random_4_22_to_5_08_pure.csv"


def load_logs(archive):
    if digest(archive)!=ARCHIVE_SHA256:
        raise ValueError("unexpected archive")
    out=[]
    with tarfile.open(archive,"r:gz") as tf:
        for name in (*STANDARD,RANDOM):
            m=tf.getmember("KuaiRand-Pure/data/"+name)
            if not m.isfile() or not 0<m.size<150_000_000:
                raise ValueError("unexpected log member")
            with tf.extractfile(m) as f:
                df=pd.read_csv(f,usecols=["user_id","video_id","time_ms","is_rand",*TASKS])
            if not df.is_rand.eq(int(name==RANDOM)).all() or not df[list(TASKS)].isin([0,1]).all().all():
                raise ValueError("invalid exposure or label")
            out.append(df.sort_values("time_ms",kind="stable"))
    return out


class Features:
    def __init__(self,prefix):
        self.users=pd.Index(prefix.user_id.unique())
        self.videos=pd.Index(prefix.video_id.unique())
        self.hist=np.zeros((2+len(self.users),12),dtype="int64")
        clicked=prefix.loc[prefix.is_click==1].groupby("user_id",sort=False).tail(12)
        for u,g in clicked.groupby("user_id",sort=False):
            self.hist[self.users.get_loc(u)+2,-len(g):]=self.videos.get_indexer(g.video_id)+2

    def encode(self,users,videos):
        u=self.users.get_indexer(users)+2
        v=self.videos.get_indexer(videos)+2
        return (torch.from_numpy(np.stack((u,v),axis=1)),torch.empty((len(u),0)),
                torch.from_numpy(self.hist[u]))


@torch.no_grad()
def logits(model,features,users,videos):
    model.eval()
    return np.concatenate([model(*features.encode(users[i:i+1024],videos[i:i+1024])).numpy()
                           for i in range(0,len(users),1024)])


def probs(z,maps):
    return np.column_stack([apply_calibrator(z[:,j],maps[key]) for j,key in enumerate(TASKS)])


def audit(model,features,frame,maps):
    z=logits(model,features,frame.user_id.to_numpy(),frame.video_id.to_numpy())
    pr=probs(z,maps)
    return {task:{"uncalibrated":binary_metrics(frame[task],expit(z[:,i])),
                  "calibrated":binary_metrics(frame[task],pr[:,i])} for i,task in enumerate(TASKS)}


def mean(values):
    return float(np.mean(values)) if values else None


def execute(archive,tower,sequence,sequence_report,output):
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(73); torch.set_num_threads(1)
    train,later,random=load_logs(archive)
    train,val,test,_=periods(train,later)
    prefix,labels=cut(train,.65)
    features=Features(prefix)
    train_sample=labels.sample(n=min(96_000,len(labels)),random_state=73)
    x=features.encode(train_sample.user_id,train_sample.video_id)
    y=torch.tensor(train_sample[list(TASKS)].to_numpy(),dtype=torch.float32)
    model=DINMMoE([len(features.users)+2,len(features.videos)+2],0,1,list(TASKS),
                  embedding_dim=8,num_experts=2,expert_hidden_dims=(32,16),
                  tower_hidden_dim=8,dropout=0.,attention_hidden_dims=(16,8))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for _ in range(3):
        model.train()
        for ix in torch.randperm(len(y)).split(512):
            pred=model(*(a[ix] for a in x))
            loss=binary_cross_entropy_with_logits(pred,y[ix])
            opt.zero_grad();loss.backward();opt.step()
    calibration=val.sample(n=min(24_000,len(val)),random_state=74)
    z=logits(model,features,calibration.user_id.to_numpy(),calibration.video_id.to_numpy())
    maps={task:fit_calibrator(z[:,j],calibration[task]) for j,task in enumerate(TASKS)}
    start,end=int(test.time_ms.min()),int(test.time_ms.max())
    random_test=random.loc[random.time_ms.between(start,end)]
    if not len(random_test) or start<=calibration.time_ms.max() or labels.time_ms.min()<=prefix.time_ms.max():
        raise ValueError("invalid chronological boundary")
    metrics={}
    for name,frame in (("ordinary",test),("randomized",random_test)):
        metrics[name]=audit(model,features,frame.sample(n=min(24_000,len(frame)),random_state=75),maps)
    pipe=Pipeline(archive,tower,sequence,sequence_report)
    # Compare the same videos under three scorers; no reranking can alter shortlist membership.
    by_task={}
    for task in TASKS:
        train_pos=train.loc[train[task]==1].groupby("user_id").video_id.agg(set).to_dict()
        if task=="is_click":
            by_task[task]=truth_for(test,set(train.video_id),train_pos)
        else:
            pos=test.loc[test[task]==1].groupby("user_id").video_id.agg(set).to_dict()
            catalog=set(train.video_id)
            by_task[task]={u:(items & catalog)-train_pos.get(u,set()) for u,items in pos.items()}
    cohort=sample_users(by_task["is_click"],1000,2030)
    results={k:{t:[] for t in TASKS} for k in ("history_ranker","din_click","din_fixed_utility")}
    for uid in cohort:
        uid=int(uid)
        _,_,hybrid,strength=pipe.candidates(uid)
        pos=np.asarray([pipe.ctx.index.vid[v] for v in hybrid])
        seq=pipe.net.scores(pipe.ctx.features(uid,pos,strength))
        pr=probs(logits(model,features,[uid]*len(hybrid),hybrid),maps)
        for key,scores in (("history_ranker",seq),("din_click",pr[:,0]),("din_fixed_utility",pr@WEIGHTS)):
            order=[hybrid[i] for i in np.argsort(-scores,kind="stable")[:20]]
            for task in TASKS:
                rel=by_task[task].get(uid,set())
                if rel:
                    results[key][task].append(dcg20(order,rel))
    data={"archive_sha256":ARCHIVE_SHA256,"upstream_commit":REVISION,
          "source_sha256":digest(Path(__file__)),"tower_snapshot_sha256":digest(tower),
          "sequence_snapshot_sha256":digest(sequence),
          "design":"DIN/MMoE; fixed prefix histories; reduced CPU configuration; 3 binary tasks, 3 epochs; one seed",
          "feature_cutoff_ms":int(prefix.time_ms.max()),"training_label_start_ms":int(labels.time_ms.min()),
          "fit_impressions":len(train_sample),"calibration_ordinary_impressions":len(calibration),
          "calibration_end_ms":int(calibration.time_ms.max()),"test_window_ms":[start,end],
          "maps":maps,"heldout_impression_metrics":metrics,
          "matched_hybrid_ranking":{"requests":len(cohort),"weights":dict(zip(TASKS,WEIGHTS)),
             "note":"Novel training-catalog positives per outcome; retrieval excludes training-clicked videos. Ordinary exposure only. No test tuning.",
             "policies":{p:{task:{"scored_users":len(v),"ndcg20":mean(v)} for task,v in groups.items()} for p,groups in results.items()}}}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:
        f.write(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","tower","sequence","sequence_report","output"):
        p.add_argument(name,type=Path)
    with threadpool_limits(limits=1):
        execute(**vars(p.parse_args()))
