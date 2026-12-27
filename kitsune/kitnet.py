"""KitNET: many small autoencoders, and one more that judges their errors."""

import numpy as np
from numba import njit
from scipy.cluster.hierarchy import linkage, to_tree


def group_features(X, largest):
    """Cluster features by correlation, splitting until no group exceeds `largest`."""
    spread = X.std(0) > 1e-12
    correlation = np.zeros((X.shape[1], X.shape[1]))
    correlation[np.ix_(spread, spread)] = np.corrcoef(X[:, spread].T.astype(float))
    distance = np.clip(1 - correlation, 0, None)
    tree = to_tree(linkage(distance[np.triu_indices(len(distance), 1)], "single"))

    def split(node):
        if node.count <= largest:
            return [sorted(node.pre_order())]
        return split(node.left) + split(node.right)

    return split(tree)


@njit(cache=True, fastmath=True)
def _step(W, b, c, x, rate):
    """Reconstruction error of x; when rate > 0 also learn from x (tied weights)."""
    hidden, inputs = W.shape
    h, z = np.empty(hidden), np.empty(inputs)
    for i in range(hidden):
        total = b[i]
        for j in range(inputs):
            total += W[i, j] * x[j]
        h[i] = 1 / (1 + np.exp(-total))
    error = 0.0
    for j in range(inputs):
        total = c[j]
        for i in range(hidden):
            total += W[i, j] * h[i]
        z[j] = 1 / (1 + np.exp(-total))
        error += (x[j] - z[j]) ** 2
    if rate > 0:
        for j in range(inputs):
            z[j] = x[j] - z[j]
        for i in range(hidden):
            back = 0.0
            for j in range(inputs):
                back += W[i, j] * z[j]
            back *= h[i] * (1 - h[i])
            for j in range(inputs):
                W[i, j] += rate * (back * x[j] + z[j] * h[i])
            b[i] += rate * back
        for j in range(inputs):
            c[j] += rate * z[j]
    return np.sqrt(error / inputs)


@njit(cache=True)
def _scale(x, low, high, learn):
    out = np.empty(len(x))
    for i in range(len(x)):
        if learn:
            low[i], high[i] = min(low[i], x[i]), max(high[i], x[i])
        out[i] = (x[i] - low[i]) / (high[i] - low[i] + 1e-16)
    return out


@njit(cache=True)
def _run(X, columns, sizes, Ws, bs, cs, low, high, rate):
    k, learn = len(sizes), rate > 0
    scores, errors = np.empty(len(X)), np.empty(k)
    for t in range(len(X)):
        x = _scale(X[t, columns], low[0], high[0], learn)
        start = 0
        for a in range(k):
            errors[a] = _step(Ws[a], bs[a], cs[a], x[start : start + sizes[a]], rate)
            start += sizes[a]
        scores[t] = _step(Ws[k], bs[k], cs[k], _scale(errors, low[1], high[1], learn), rate)
    return scores


class KitNET:
    """Learns in one pass, one packet at a time, then scores new packets.

    largest: most features per autoencoder (the paper's m, tested at 1 and 10)
    """

    def __init__(self, largest=10, ratio=0.75, rate=0.1, seed=0):
        self.largest, self.ratio, self.rate, self.seed = largest, ratio, rate, seed

    def fit(self, X, mapping_rows):
        """Group features on the first rows, then train on the remaining rows."""
        groups = group_features(X[:mapping_rows], self.largest)
        self.groups_ = groups
        self.columns_ = np.concatenate(groups).astype(np.int64)
        self.sizes_ = np.array([len(g) for g in groups])
        rng = np.random.default_rng(self.seed)
        self.weights_, self.b_, self.c_ = [], [], []
        for inputs in [*self.sizes_, len(groups)]:
            hidden = int(np.ceil(inputs * self.ratio))
            self.weights_.append(rng.uniform(-1 / inputs, 1 / inputs, (hidden, inputs)))
            self.b_.append(np.zeros(hidden))
            self.c_.append(np.zeros(inputs))
        widths = (len(self.columns_), len(groups))
        self.low_ = [np.full(w, np.inf) for w in widths]
        self.high_ = [np.full(w, -np.inf) for w in widths]
        self.train_scores_ = self._run(X[mapping_rows:], self.rate)
        return self

    def _run(self, X, rate):
        from numba.typed import List
        lists = [List(v) for v in (self.weights_, self.b_, self.c_, self.low_, self.high_)]
        return _run(X.astype(np.float64), self.columns_, self.sizes_, *lists, rate)

    def score(self, X):
        """Anomaly score of each packet. Nothing is learned here."""
        return self._run(X, 0.0)
