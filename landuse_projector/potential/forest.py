"""Hard-vote binary random forest for LEAS.

LEAS trains one 2-class forest per land-use class and uses the share of trees
voting for class 1. Built on scikit-learn decision trees: each tree sees
round(0.66 * N) rows drawn without replacement, considers min(mtry, J) features
per split, and votes with a hard 0/1 label.

``threads`` fits and predicts trees in a thread pool. Every tree's rows and seed
are drawn before any tree is fitted, and votes are summed in tree order, so the
result is identical for any thread count.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.tree import DecisionTreeClassifier

SUBSAMPLE_RATIO = 0.66


def round_half_up(x: float) -> int:
    """ALGLIB's round: floor(x + 0.5)."""
    return int(math.floor(x + 0.5))


def _class_error(p0: np.ndarray, p1: np.ndarray, y: np.ndarray) -> float:
    """ALGLIB's classification RMS error over two classes."""
    n = y.shape[0]
    err = (p0 - (y == 0)) ** 2 + (p1 - (y == 1)) ** 2
    return float(np.sqrt(err.sum() / (2 * n)))


class HardVoteForest:
    def __init__(self, n_trees: int, mtry: int, seed: int, threads: int = 1):
        if n_trees < 1:
            raise ValueError("n_trees must be >= 1")
        if threads < 1:
            raise ValueError("threads must be >= 1")
        self.threads = int(threads)
        self.n_trees = int(n_trees)
        self.mtry = int(mtry)
        self.seed = int(seed)
        self.trees: list[DecisionTreeClassifier] = []
        self.subsets: list[np.ndarray] = []
        self._rmse: float | None = None
        self._oob_rmse: float | None = None

    def fit(self, X, y) -> HardVoteForest:
        X = np.asarray(X)
        y = np.asarray(y).astype(np.int64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be a non-empty (N, J) matrix matching y")
        if self.mtry < 1:
            raise ValueError("mtry must be >= 1")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be 0 or 1")
        n, nj = X.shape
        size = max(round_half_up(SUBSAMPLE_RATIO * n), 1)
        gen = np.random.Generator(np.random.PCG64(self.seed))
        plan = []
        for _ in range(self.n_trees):
            rows = np.sort(gen.choice(n, size=size, replace=False))
            state = int(gen.integers(0, 2**31 - 1))
            plan.append((rows, state))

        def fit_one(job):
            rows, state = job
            tree = DecisionTreeClassifier(
                criterion="gini", splitter="best",
                max_features=min(self.mtry, nj), random_state=state,
            )
            return tree.fit(X[rows], y[rows])

        self.trees = self._map(fit_one, plan)
        self.subsets = [rows for rows, _ in plan]
        self._report(X, y)
        return self

    def _map(self, fn, items) -> list:
        """``[fn(x) for x in items]``, in order, on ``threads`` threads."""
        if self.threads == 1 or len(items) < 2:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=min(self.threads, len(items))) as ex:
            return list(ex.map(fn, items))

    def _votes(self, X) -> np.ndarray:
        """(n_trees, N) array of 0/1 class votes."""
        return np.stack(self._map(lambda t: t.predict(X), self.trees)).astype(np.int64)

    def _report(self, X, y) -> None:
        votes = self._votes(X)
        ones = votes.sum(axis=0).astype(np.float64)
        p1 = ones / self.n_trees
        self._rmse = _class_error(1.0 - p1, p1, y)
        seen = np.zeros(votes.shape, bool)
        for t, rows in enumerate(self.subsets):
            seen[t, rows] = True
        oob = ~seen
        count = oob.sum(axis=0).astype(np.float64)
        ones_oob = (votes * oob).sum(axis=0).astype(np.float64)
        denom = np.maximum(count, 1.0)
        q1 = ones_oob / denom
        q0 = (count - ones_oob) / denom   # both 0 for a point never out of bag
        self._oob_rmse = _class_error(q0, q1, y)

    def predict_share(self, X) -> np.ndarray:
        """Fraction of trees voting class 1 (ALGLIB sums 1.0 per vote, then scales by 1/ntrees)."""
        if not self.trees:
            raise RuntimeError("forest is not fitted")
        X = np.asarray(X, dtype=np.float32)   # sklearn trees compare in float32 anyway
        ones = np.zeros(X.shape[0], np.float64)
        for v in self._map(lambda t: t.predict(X), self.trees):
            ones += v
        return ones * (1.0 / self.n_trees)

    @property
    def rmse(self) -> float:
        if self._rmse is None:
            raise RuntimeError("forest is not fitted")
        return self._rmse

    @property
    def oob_rmse(self) -> float:
        if self._oob_rmse is None:
            raise RuntimeError("forest is not fitted")
        return self._oob_rmse
