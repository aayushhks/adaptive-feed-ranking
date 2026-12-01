"""Load ordinary KuaiRand-Pure impressions and keep timestamp ties together."""
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ["user_id", "video_id", "time_ms", "is_click"]
STANDARD = ("log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv")


def read_standard(root):
    frames = []
    for name in STANDARD:
        paths = list(Path(root).rglob(name))
        if len(paths) != 1:
            raise ValueError(f"expected one {name} under {root}; found {len(paths)}")
        frame = pd.read_csv(paths[0], usecols=FIELDS + ["is_rand"], dtype="int64")
        if frame.empty or not frame.is_rand.eq(0).all():
            raise ValueError("expected nonempty ordinary-exposure logs only")
        if not frame.is_click.isin([0, 1]).all() or (frame[FIELDS[:3]] < 0).any().any():
            raise ValueError("invalid identifiers, timestamps, or labels")
        frames.append(frame[FIELDS].sort_values("time_ms", kind="stable"))
    return frames


def cut(frame, fraction):
    if not 0 < fraction < 1 or len(frame) < 2:
        raise ValueError("split needs two periods")
    ts = frame.time_ms.to_numpy()
    if (np.diff(ts) < 0).any():
        raise ValueError("timestamps must be sorted")
    pivot = ts[min(len(ts)-1, max(1, int(len(ts)*fraction)))]
    pos = int(np.searchsorted(ts, pivot))
    if pos == 0:
        pos = int(np.searchsorted(ts, pivot, side="right"))
    if pos == 0 or pos == len(ts):
        raise ValueError("cannot split a single timestamp")
    return frame.iloc[:pos], frame.iloc[pos:]


def periods(train, later):
    # Files have a small boundary overlap. Never let those events enter a holdout.
    future = later.loc[later.time_ms > train.time_ms.max()]
    val, test = cut(future, .5)
    return train, val, test, len(later)-len(future)


def histories(train):
    return {int(u): set(g.video_id.unique()) for u, g in
            train.loc[train.is_click == 1].groupby("user_id", sort=False)}


def truth_for(frame, catalog, seen):
    observed = histories(frame)
    return {int(u): (observed.get(u, set()) & catalog) - seen.get(u, set())
            for u in frame.user_id.unique()}


def popularity(train):
    counts = train.groupby("video_id").is_click.sum()
    return sorted(counts.index.tolist(), key=lambda v: (-counts[v], v))


def dcg20(order, relevant):
    if not relevant:
        return 0.
    weights = 1 / np.log2(np.arange(2, 22))
    gain = sum(w for v, w in zip(order, weights) if v in relevant)
    return float(gain / weights[:min(20, len(relevant))].sum())
