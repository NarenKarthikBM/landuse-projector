"""Start-to-end class transition count matrix."""
from __future__ import annotations

import numpy as np


def transition_counts(start: np.ndarray, end: np.ndarray, n: int) -> np.ndarray:
    s = np.asarray(start).astype(np.int64).ravel()
    e = np.asarray(end).astype(np.int64).ravel()
    ok = (s >= 1) & (s <= n) & (e >= 1) & (e <= n)
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (s[ok] - 1, e[ok] - 1), 1)
    return m
