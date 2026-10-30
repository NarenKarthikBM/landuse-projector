"""Map-error floor from reverting change (A->B->A).

A cell that changes in m0->m1 into class k is "gained into k"; it "reverts"
when m2 equals m0 there. Such changes cannot be real land-use trajectories
under a one-way model, so their share is a floor on map error.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from landuse_projector.io.raster import is_nodata, read_raster


@dataclass
class ReversionResult:
    """``per_class[k] = {"gained", "reverted", "share"}`` for k in 1..n.

    ``share`` is reverted / gained, NaN when nothing was gained (or, for the
    overall ``share``, when nothing changed).
    """

    per_class: dict[int, dict[str, int | float]]
    reverted: int
    changed: int
    share: float


def _valid(arr: np.ndarray, n: int, nodata: float | None) -> np.ndarray:
    ok = (arr >= 1) & (arr <= n)
    if nodata is not None:
        nd = nodata
        if not (isinstance(nd, float) and np.isnan(nd)):
            nd = int(nd) & 0xFF  # Byte masking
        ok &= ~is_nodata(arr, nd)
    return ok


def reversion(maps: Sequence[np.ndarray], n: int, nodata: float | None) -> ReversionResult:
    if len(maps) < 3:
        raise ValueError("needs three or more dated maps")
    arrs = [np.asarray(m) for m in maps]
    if any(a.shape != arrs[0].shape for a in arrs):
        raise ValueError("maps must have the same shape")
    gained = np.zeros(n + 1, np.int64)
    reverted = np.zeros(n + 1, np.int64)
    for m0, m1, m2 in zip(arrs, arrs[1:], arrs[2:], strict=False):
        ok = _valid(m0, n, nodata) & _valid(m1, n, nodata) & _valid(m2, n, nodata)
        ch = ok & (m0 != m1)
        k = m1[ch].astype(np.int64)
        gained += np.bincount(k, minlength=n + 1)
        reverted += np.bincount(k[m2[ch] == m0[ch]], minlength=n + 1)
    per_class = {
        c: {
            "gained": int(gained[c]),
            "reverted": int(reverted[c]),
            "share": float(reverted[c] / gained[c]) if gained[c] else float("nan"),
        }
        for c in range(1, n + 1)
    }
    changed, rev = int(gained.sum()), int(reverted.sum())
    return ReversionResult(per_class, rev, changed, rev / changed if changed else float("nan"))


def reversion_from_paths(paths: Sequence[Path], n: int) -> ReversionResult:
    if len(paths) < 3:
        raise ValueError("needs three or more dated maps")
    rasters = [read_raster(p) for p in paths]
    for p, r in zip(paths[1:], rasters[1:], strict=True):
        if not r.grid.same_as(rasters[0].grid):
            raise ValueError(f"grid of {p} does not match {paths[0]}")
    return reversion([r.data for r in rasters], n, rasters[0].nodata)
