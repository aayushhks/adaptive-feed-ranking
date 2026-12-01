"""Train Feedstack's causal two-tower retriever and freeze vectors for the combined pipeline."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from feedstack.models.two_tower import TwoTowerRecommender
from feedstack.retrieval import _get_user_embeddings_batch
from threadpoolctl import threadpool_limits

from .benchmark import ARCHIVE_SHA256, logs_from
from .feeds import read_standard


REVISION = "5446b4c85e3fcfe49de8619778289c6b8d9b2172"
CONFIG = dict(embedding_dim=32, hidden_dim=64, feature_dim=8, max_history=12,
              epochs=3, batch_size=512, seed=73, device="cpu", use_history=True)


def build(archive, output):
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory() as tmp:
        logs_from(archive, Path(tmp))  # pins the archive; only the training file is fitted
        train, _ = read_standard(tmp)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        start = perf_counter()
        net = TwoTowerRecommender(**CONFIG).fit(train)
        users = net.user_ids
        embeddings = _get_user_embeddings_batch(net, users)
        elapsed = perf_counter() - start
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, version="combined-retrieval-v1", archive_sha256=ARCHIVE_SHA256,
                            upstream=REVISION, config=json.dumps(CONFIG,sort_keys=True),
                            user_ids=np.asarray(users,dtype="int64"), user_vectors=embeddings,
                            item_ids=np.asarray(net.item_ids,dtype="int64"), item_vectors=net.item_vectors,
                            losses=net.training_history, fit_and_freeze_seconds=elapsed,
                            train_rows=len(train), train_end_ms=int(train.time_ms.max()))
    print(f"Froze {len(users)} user vectors and {len(net.item_ids)} item vectors.",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    build(args.archive,args.output)
