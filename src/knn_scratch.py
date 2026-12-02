"""K-Nearest Neighbours implemented from scratch with NumPy only.

sklearn-compatible (fit / predict / predict_proba) so it can be placed in a Pipeline,
cross-validated and compared with the library implementation on identical inputs.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class KNNScratch(ClassifierMixin, BaseEstimator):
    def __init__(self, k=5, batch_size=256):
        self.k = k
        self.batch_size = batch_size

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_, self.y_ = np.unique(y, return_inverse=True)   # labels -> 0..C-1
        self.sq_norm_ = (self.X_ ** 2).sum(axis=1)
        return self

    def _distances(self, A):
        """Euclidean distance matrix (n_A x n_train) using
        ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b  (vectorised, no Python loops)."""
        d2 = (A ** 2).sum(axis=1)[:, None] + self.sq_norm_[None, :] - 2.0 * A @ self.X_.T
        np.maximum(d2, 0.0, out=d2)          # numerical noise can give tiny negatives
        return np.sqrt(d2)

    def _neighbours(self, A):
        D = self._distances(A)
        # stable sort -> deterministic tie-breaking (lower training index first)
        idx = np.argsort(D, axis=1, kind="stable")[:, : self.k]
        return idx, np.take_along_axis(D, idx, axis=1)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_cls = len(self.classes_)
        out = np.zeros((X.shape[0], n_cls))
        for s in range(0, X.shape[0], self.batch_size):
            idx, _ = self._neighbours(X[s: s + self.batch_size])
            labels = self.y_[idx]                                  # (b, k)
            for c in range(n_cls):
                out[s: s + self.batch_size, c] = (labels == c).mean(axis=1)  # vote share
        return out

    def predict(self, X):
        # argmax returns the first max -> ties go to the lowest class index
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def explain(self, x):
        """Manual trace of ONE prediction (used in the practical defense)."""
        x = np.asarray(x, dtype=np.float64).reshape(1, -1)
        idx, dist = self._neighbours(x)
        idx, dist = idx[0], dist[0]
        labels = self.classes_[self.y_[idx]]
        votes = {int(c): int((labels == c).sum()) for c in self.classes_}
        pred = max(votes, key=lambda c: (votes[c], -c))
        return {"neighbour_index": idx, "distance": dist, "neighbour_label": labels,
                "votes": votes, "prediction": pred}
