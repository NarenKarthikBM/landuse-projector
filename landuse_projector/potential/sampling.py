"""Training-sample selection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landuse_projector.io.raster import is_nodata
from landuse_projector.rng import UniformStream

_GRID = 32768          # values per 15-bit draw


@dataclass
class SampleSet:
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray
    bg_rows: np.ndarray
    bg_cols: np.ndarray
    k_max: int
    totals: np.ndarray   # per class value 0..K (index 0 unused)
    sampled: np.ndarray  # per class value 0..K (index 0 unused)


def _nodata_mask(lulc: np.ndarray, nodata: float | None) -> np.ndarray:
    if nodata is not None and lulc.dtype == np.uint8 and np.isfinite(nodata):
        nodata = int(nodata) % 256          # low byte for uint8 maps
    return is_nodata(lulc, nodata)


def sample_map(lulc: np.ndarray, nodata: float | None, rate: float,
               stream: UniformStream) -> SampleSet:
    """Draw the training sample from a land-use map.

    One uniform per cell holding 0 or a class 1 to K, in row-major order; the cell is
    taken when the uniform is below ``rate``.
    """
    lulc = np.asarray(lulc)
    valid = ~_nodata_mask(lulc, nodata)
    if lulc.dtype.kind == "f":
        valid &= np.isfinite(lulc)
    k_max = int(lulc[valid].max()) if valid.any() else 0
    k_max = max(k_max, 0)
    cand = valid & (lulc >= 0) & (lulc <= k_max) & (lulc == np.floor(lulc))
    r, c = np.nonzero(cand)
    v = lulc[r, c].astype(np.int64)
    take = stream.uniform(r.size) < rate if r.size else np.zeros(0, bool)
    cls = take & (v >= 1)
    bg = take & (v == 0)
    totals = np.bincount(v[v >= 1], minlength=k_max + 1)[:k_max + 1].astype(np.int64)
    sampled = np.bincount(v[cls], minlength=k_max + 1)[:k_max + 1].astype(np.int64)
    totals[0] = sampled[0] = 0
    return SampleSet(r[cls], c[cls], v[cls], r[bg], c[bg], k_max, totals, sampled)


def draw_int30(stream: UniformStream, n: int) -> np.ndarray:
    """n integers uniform in 0 to 2**30 - 1, each from two 15-bit draws."""
    hi = np.minimum((stream.uniform(n) * _GRID).astype(np.int64), _GRID - 1)
    lo = np.minimum((stream.uniform(n) * _GRID).astype(np.int64), _GRID - 1)
    return hi * _GRID + lo


def background_share(n_positive: int, n_negative: int) -> float:
    """Chance that a positive row is replaced by a background point."""
    if n_positive > 0 and n_negative / n_positive >= 0.3:
        return 0.1
    return 0.5


def balance_rows(is_positive: np.ndarray, n_negative: int, pool_size: int,
                 stream: UniformStream) -> np.ndarray:
    """Per row, the pool index that overwrites it, or -1.

    Draws one uniform per positive row for the test, then a 30-bit integer per positive row
    for the pool index, so every index of a pool up to 2**30 points is reachable. No draws
    when the pool is empty.
    """
    is_positive = np.asarray(is_positive, bool)
    out = np.full(is_positive.shape[0], -1, np.int64)
    pos = np.flatnonzero(is_positive)
    if pool_size <= 0 or pos.size == 0:
        return out
    p = background_share(pos.size, n_negative)
    hit = stream.uniform(pos.size) < p
    pick = (draw_int30(stream, pos.size) * pool_size) >> 30
    out[pos[hit]] = pick[hit]
    return out
