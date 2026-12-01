"""Two ranking policies over the same training-only candidate set."""
import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .feeds import cut


class ItemIndex:
    def __init__(self, frame, neighbours=40):
        if neighbours < 1:
            raise ValueError("neighbours must be positive")
        self.items, vi = np.unique(frame.video_id.to_numpy(), return_inverse=True)
        users, ui = np.unique(frame.user_id.to_numpy(), return_inverse=True)
        self.uid = dict(zip(users, range(len(users))))
        self.vid = dict(zip(self.items, range(len(self.items))))
        y = frame.is_click.to_numpy()
        self.clicks = np.bincount(vi, weights=y, minlength=len(self.items))
        shows = np.bincount(vi, minlength=len(self.items))
        prior = float(y.mean())
        self.ctr = (self.clicks + 10*prior) / (shows + 10)
        usr_shows = np.bincount(ui, minlength=len(users))
        self.user_ctr = (np.bincount(ui, weights=y, minlength=len(users)) + 10*prior) / (usr_shows+10)
        self.prior = prior
        pos = y == 1
        interactions = csr_matrix((np.ones(int(pos.sum()), dtype=np.float32),
                                   (ui[pos], vi[pos])), shape=(len(users), len(self.items)))
        interactions.data[:] = 1  # a user's repeated clicks count once per video
        self.history = interactions
        counts = np.asarray(interactions.sum(axis=0)).ravel()
        norm = (interactions @ diags(1 / np.sqrt(np.maximum(counts, 1)))).tocsr()
        self.near = []
        # Bound the temporary similarity matrix, including on larger catalogs.
        for start in range(0, len(self.items), 128):
            m = (norm[:, start:start+128].T @ norm).tocsr()
            for row in range(m.shape[0]):
                lo, hi = m.indptr[row:row+2]
                cols, vals = m.indices[lo:hi], m.data[lo:hi]
                keep = cols != start+row
                cols, vals = cols[keep], vals[keep]
                best = np.lexsort((cols, -vals))[:neighbours]
                self.near.append((cols[best], vals[best]))

    def state(self, uid):
        u = self.uid.get(uid)
        if u is None:
            return np.array([], dtype=int), self.prior
        return self.history.indices[self.history.indptr[u]:self.history.indptr[u+1]], self.user_ctr[u]

    def affinities(self, history):
        score = np.zeros(len(self.items), dtype=np.float32)
        for i in history:
            idx, sim = self.near[i]
            score[idx] += sim
        return score

    def features(self, uid, idx, strength):
        history, user_ctr = self.state(uid)
        return np.column_stack([np.log1p(self.clicks[idx]), self.ctr[idx], np.log1p(strength[idx]),
                                np.full(len(idx), np.log1p(len(history))), np.full(len(idx), user_ctr)])

    def candidates(self, uid, budget):
        history, _ = self.state(uid)
        strength = self.affinities(history)
        strength[history] = -np.inf
        idx = np.lexsort((self.items, -self.clicks, -strength))
        idx = idx[:min(budget, len(self.items)-len(history))]
        return idx, strength

    def rank(self, uid, budget, neural=None):
        idx, strength = self.candidates(uid, budget)
        if neural is not None and len(idx):
            p = neural.predict_proba(self.features(uid, idx, strength))[:,1]
            idx = idx[np.argsort(-p, kind="stable")]
        return self.items[idx[:20]].tolist()


def fit_neural(train, seed=73, max_impressions=80000):
    prefix, labels = cut(train, .65)
    # Every feature for a training label comes from the strictly earlier prefix.
    index = ItemIndex(prefix)
    labels = labels.loc[labels.video_id.isin(index.vid)]
    if len(labels) > max_impressions:
        labels = labels.sample(n=max_impressions, random_state=seed)
    batches, ys = [], []
    for uid, rows in labels.groupby("user_id", sort=True):
        idx = rows.video_id.map(index.vid).to_numpy(dtype=int)
        history, _ = index.state(uid)
        ok = ~np.isin(idx, history)
        if ok.any():
            batches.append(index.features(uid, idx[ok], index.affinities(history)))
            ys.extend(rows.is_click.to_numpy()[ok])
    if len(set(ys)) != 2:
        raise ValueError("need both positive and negative eligible impressions to train the MLP")
    net = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(16,), random_state=seed,
                                                       max_iter=60, batch_size=min(256,len(ys))))
    net.fit(np.vstack(batches), ys)
    return net, len(ys)
