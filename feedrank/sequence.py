"""Candidate-conditioned recent-history rerankers and matched order ablations."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from .models import ItemIndex

WINDOW, DIM, BUDGET = 12, 32, 100
HIDDEN, EPOCHS, BATCH, NEGATIVES = 24, 12, 256, 6
MODES = ("aggregate", "unordered", "ordered")
BASE = 6  # five original aggregate features plus first-stage rank


class SequenceContext:
    def __init__(self, frame, seed=73):
        self.index = idx = ItemIndex(frame)
        # Factorize only this feature period, never validation/test labels.
        # The MLP consumes cosines, not coordinates: it transfers across refitted bases.
        dim = min(DIM, min(idx.history.shape) - 1)
        if dim < 1:
            raise ValueError("at least two users and items required for item embeddings")
        svd = TruncatedSVD(n_components=dim, n_iter=5, random_state=seed).fit(idx.history)
        vectors = svd.components_.T * np.sqrt(svd.singular_values_)
        self.vectors = np.ascontiguousarray(vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12), dtype=np.float32)
        self.recent = np.full((len(idx.uid), WINDOW), -1, dtype=np.int32)
        latest = (frame.loc[frame.is_click == 1].sort_values(["time_ms", "video_id"], kind="stable")
                  .groupby("user_id", sort=False).tail(WINDOW))
        for uid, rows in latest.groupby("user_id", sort=False):
            ids = rows.video_id.map(idx.vid).to_numpy(dtype=np.int32)[::-1]
            self.recent[idx.uid[uid], :len(ids)] = ids

    def features(self, uid, candidates, strength):
        idx = self.index
        base = idx.features(uid, candidates, strength)
        x = np.zeros((len(candidates), BASE + WINDOW*2), dtype=np.float32)
        x[:, :BASE-1] = base
        x[:, BASE-1] = np.log1p(np.arange(len(candidates)))
        row = idx.uid.get(uid)
        if row is not None:
            hist = self.recent[row]
            valid = hist[hist >= 0]
            if len(valid):
                x[:, BASE:BASE+len(valid)] = self.vectors[candidates] @ self.vectors[valid].T
                x[:, BASE+WINDOW:BASE+WINDOW+len(valid)] = 1
        return x


def ablate(features, mode):
    """Same candidate rows, architecture and labels; change only history information."""
    if mode == "ordered":
        return features
    x = features.copy()
    if mode == "aggregate":
        x[:, BASE:] = 0
    elif mode == "unordered":
        mask = x[:, BASE+WINDOW:] != 0
        values = np.where(mask, x[:, BASE:BASE+WINDOW], -np.inf)
        # Keep all similarities and lengths, but make order unrecoverable (even when negative).
        x[:, BASE:BASE+WINDOW] = np.where(mask, np.sort(values, axis=1)[:, ::-1], 0)
    else:
        raise ValueError("unknown history mode")
    return x


def training_pairs(ctx, targets, seed):
    """Pair each retrieved positive with up to six unrewarded candidates for the same user."""
    rng = np.random.default_rng(seed)
    pos, neg, nusers, hits = [], [], 0, 0
    for uid in sorted(targets):
        if not targets[uid]:
            continue
        idx, strength = ctx.index.candidates(uid, BUDGET)
        hit = np.isin(ctx.index.items[idx], list(targets[uid]))
        ps, ns = np.flatnonzero(hit), np.flatnonzero(~hit)
        if not len(ps) or not len(ns):
            continue
        x = ctx.features(uid, idx, strength)
        nusers += 1
        hits += len(ps)
        for p in ps:
            # Give high-ranked hard candidates a chance without restricting all training to them.
            high = ns[ns < 20]
            hard = rng.choice(high, min(NEGATIVES//2, len(high)), replace=False)
            rest = np.setdiff1d(ns, hard)
            other = rng.choice(rest, min(NEGATIVES-len(hard), len(rest)), replace=False)
            samples = np.concatenate([hard, other])
            pos.append(np.repeat(x[p:p+1], len(samples), axis=0))
            neg.append(x[samples])
    if not pos:
        raise ValueError("no eligible positive/negative training pairs")
    return np.vstack(pos), np.vstack(neg), {"users_with_pairs": nusers, "retrieved_positive_items": hits}


@dataclass
class PairNet:
    mean: np.ndarray
    scale: np.ndarray
    w: np.ndarray
    b: np.ndarray
    v: np.ndarray

    def scores(self, x):
        return np.tanh(((x-self.mean)/self.scale) @ self.w + self.b) @ self.v

    @classmethod
    def fit(cls, pos, neg, seed=73):
        # Shared scorer for both members: minimize softplus(-(s_pos - s_neg)) with Adam.
        rng = np.random.default_rng(seed)
        all_x = np.vstack((pos, neg))
        mean, scale = all_x.mean(0, dtype=np.float64).astype("f"), all_x.std(0, dtype=np.float64).astype("f")
        scale[scale < 1e-5] = 1
        pos, neg = (pos-mean)/scale, (neg-mean)/scale
        d = pos.shape[1]
        w = rng.normal(0, 1/np.sqrt(d), (d,HIDDEN)).astype("f")
        b = np.zeros(HIDDEN, dtype="f")
        v = rng.normal(0, 1/np.sqrt(HIDDEN), HIDDEN).astype("f")
        params = (w,b,v)
        m, z = [[np.zeros_like(p) for p in params] for _ in range(2)]
        step = 0
        for _ in range(EPOCHS):
            order = rng.permutation(len(pos))
            for start in range(0,len(order),BATCH):
                ix = order[start:start+BATCH]
                a, n = pos[ix], neg[ix]
                hp, hn = np.tanh(a@w+b), np.tanh(n@w+b)
                g = -expit(-((hp-hn)@v))/len(ix)
                gp, gn = (g[:,None]*v)*(1-hp**2), (-g[:,None]*v)*(1-hn**2)
                grads = (a.T@gp+n.T@gn+1e-4*w, (gp+gn).sum(0), (hp-hn).T@g+1e-4*v)
                step += 1
                for j,(p,grad) in enumerate(zip(params,grads)):
                    m[j] = .9*m[j]+.1*grad
                    z[j] = .999*z[j]+.001*grad**2
                    p -= .001*(m[j]/(1-.9**step))/(np.sqrt(z[j]/(1-.999**step))+1e-8)
        return cls(mean, scale, w, b, v)


def rerank(ctx, uid, candidates, strength, net, mode="ordered"):
    if not len(candidates):
        return candidates
    x = ablate(ctx.features(uid, candidates, strength), mode)
    return candidates[np.argsort(-net.scores(x), kind="stable")[:20]]
