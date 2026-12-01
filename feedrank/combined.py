"""Shared serving/evaluation path: two retrieval sources, history ranking, and tag/author diversity."""
import json
from pathlib import Path
import tarfile
import faiss
import numpy as np
import pandas as pd

from feedstack.retrieval import FAISSRetriever
from feedstack.reranking import DiversityMetadata, mmr_order
from .benchmark import ARCHIVE_SHA256, digest
from .combined_retrieval import REVISION
from .sequence_serving import load_bundle

BUDGET, TOP, MMR = 100, 20, .25
PROFILES = ("itemcf","tower","hybrid","hybrid_sequence","hybrid_sequence_diverse")


def read_metadata(archive):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("unexpected archive")
    with tarfile.open(archive,"r:gz") as tf:
        m=tf.getmember("KuaiRand-Pure/data/video_features_basic_pure.csv")
        if not m.isfile() or not 0 < m.size < 80_000_000:
            raise ValueError("invalid metadata member")
        with tf.extractfile(m) as stream:
            return DiversityMetadata(pd.read_csv(stream,usecols=["video_id","author_id","tag"]))


def fuse(first, second, limit):
    """Alternate sources with stable deduplication and fill from remaining candidates."""
    out=dict.fromkeys(x for pair in zip(first,second) for x in pair)
    out.update(dict.fromkeys(first))
    out.update(dict.fromkeys(second))
    return list(out)[:limit]


class Pipeline:
    def __init__(self, archive, tower_file, sequence_file, sequence_report):
        report=json.loads(Path(sequence_report).read_text())
        if report["archive_sha256"]!=ARCHIVE_SHA256 or digest(sequence_file)!=report["reload"]["sha256"]:
            raise ValueError("sequence snapshot does not match its benchmark")
        self.ctx,self.net,_,budget=load_bundle(sequence_file)
        if budget!=BUDGET:
            raise ValueError("incompatible retrieval budget")
        self.metadata=read_metadata(archive)
        with np.load(tower_file,allow_pickle=False) as a:
            if (a["version"].item()!="combined-retrieval-v1" or a["archive_sha256"].item()!=ARCHIVE_SHA256 or
                a["upstream"].item()!=REVISION or a["train_end_ms"].item()!=report["split"]["train_end_ms"]):
                raise ValueError("incompatible two-tower snapshot")
            self.users=dict(zip(map(int,a["user_ids"]),range(len(a["user_ids"]))))
            self.user_vectors=a["user_vectors"]
            ids, vectors=a["item_ids"],a["item_vectors"]
            self.fit={"config":json.loads(a["config"].item()),"training_rows":int(a["train_rows"]),
                      "epoch_losses":a["losses"].tolist(),"training_cutoff_ms":int(a["train_end_ms"])}
        if set(ids)!=set(self.ctx.index.items) or set(self.users)!=set(self.ctx.index.uid):
            raise ValueError("stage catalogs or user dictionaries disagree")
        if set(ids)-set(self.metadata.lookup):
            raise ValueError("static metadata is incomplete")
        faiss.omp_set_num_threads(1)
        self.search=FAISSRetriever(index_type="ivf",n_lists=64,n_probe=12,seed=73)
        self.search.build_index(vectors,list(ids))

    def candidates(self, uid):
        idx=self.ctx.index
        base, strength=idx.candidates(uid,BUDGET)
        cf=list(map(int,idx.items[base]))
        history,_=idx.state(uid)
        if uid not in self.users or not len(history):
            return cf,cf.copy(),cf.copy(),strength
        seen=set(map(int,idx.items[history]))
        size=min(len(idx.items), BUDGET+len(seen))
        raw,_,_=self.search.search(self.user_vectors[self.users[uid]:self.users[uid]+1],size)
        fresh=dict.fromkeys(int(v) for v in raw[0] if v not in seen)
        fresh.update(dict.fromkeys(cf))  # fill if an IVF partition has too few unseen hits
        tower=list(fresh)[:len(cf)]
        return cf,tower,fuse(cf,tower,len(cf)),strength

    def lists(self,uid):
        cf,tower,hybrid,strength=self.candidates(uid)
        pools={"itemcf":cf,"tower":tower,"hybrid":hybrid}
        if not hybrid:
            return pools,{p:[] for p in PROFILES}
        positions=np.asarray([self.ctx.index.vid[v] for v in hybrid],dtype=np.int64)
        scores=self.net.scores(self.ctx.features(uid,positions,strength))
        sequence=[hybrid[i] for i in np.argsort(-scores,kind="stable")]
        similarity,*_=self.metadata.similarities(sequence)
        order,_=mmr_order(similarity,MMR,min(TOP,len(sequence)))
        return pools,{"itemcf":cf[:TOP],"tower":tower[:TOP],"hybrid":hybrid[:TOP],
                      "hybrid_sequence":sequence[:TOP],"hybrid_sequence_diverse":[sequence[i] for i in order]}

    def recommend(self,uid,policy):
        if policy not in PROFILES:
            raise ValueError("unknown profile")
        # Serving the baseline must not pay for the two-tower lookup or sequence model.
        if policy=="itemcf":
            return self.ctx.index.rank(uid,BUDGET)
        if policy in ("tower","hybrid"):
            sources=self.candidates(uid)
            return sources[1 if policy=="tower" else 2][:TOP]
        return self.lists(uid)[1][policy]
