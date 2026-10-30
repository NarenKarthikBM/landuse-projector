"""Gradient-boosted potential model: one HistGradientBoostingClassifier per class."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from landuse_projector.potential.forest import _class_error


class BoostedModel:
    """Same interface as ``HardVoteForest``; ``predict_share`` is the boosted P(y = 1)."""

    def __init__(self, n_iter: int, mtry: int, seed: int, learning_rate: float = 0.1,
                 max_leaf_nodes: int = 31):
        if n_iter < 1:
            raise ValueError("n_iter must be >= 1")
        self.n_iter = int(n_iter)
        self.mtry = int(mtry)
        self.seed = int(seed)
        self.learning_rate = float(learning_rate)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self._clf: HistGradientBoostingClassifier | None = None
        self._constant: float | None = None    # set when y has a single label
        self._rmse: float | None = None

    def fit(self, X, y) -> BoostedModel:
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be 2-D with one label per row")
        labels = np.unique(y)
        if labels.size == 1:
            self._clf, self._constant = None, float(labels[0])
        else:
            nj = X.shape[1]
            self._constant = None
            self._clf = HistGradientBoostingClassifier(
                max_iter=self.n_iter, learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes, max_features=min(self.mtry, nj) / nj,
                early_stopping=False, random_state=self.seed).fit(X, y)
        p1 = self.predict_share(X)
        self._rmse = _class_error(1.0 - p1, p1, y)
        return self

    def predict_share(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if self._constant is not None:
            return np.full(X.shape[0], self._constant, np.float64)
        if self._clf is None:
            raise RuntimeError("model is not fitted")
        return self._clf.predict_proba(X)[:, 1].astype(np.float64)

    @property
    def rmse(self) -> float:
        if self._rmse is None:
            raise RuntimeError("model is not fitted")
        return self._rmse

    @property
    def oob_rmse(self) -> float:
        return float("nan")
