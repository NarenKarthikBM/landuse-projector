"""Training-sample selection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio

from landuse_projector.io.raster import is_nodata, read_rows, row_strips, strip_rows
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


def _valid(lulc: np.ndarray, nodata: float | None) -> np.ndarray:
    valid = ~_nodata_mask(lulc, nodata)
    if lulc.dtype.kind == "f":
        valid &= np.isfinite(lulc)
    return valid


def sample_raster(path, rate: float, stream: UniformStream, strip: int = 0) -> SampleSet:
    """:func:`sample_map` of the raster at ``path`` read in row strips; the same sample and the
    same stream draws (one pass for the class maximum, one for the draws)."""
    with rasterio.open(path) as ds:
        nodata, step = ds.nodata, strip or strip_rows(ds.width)
        k_max = None
        for r0, r1 in row_strips(ds.height, step):
            a = read_rows(ds, r0, r1)
            v = a[_valid(a, nodata)]
            if v.size:
                m = v.max()
                k_max = m if k_max is None else max(k_max, m)
        k_max = max(int(k_max) if k_max is not None else 0, 0)
        parts: dict[str, list[np.ndarray]] = {k: [] for k in ("r", "c", "v", "br", "bc")}
        totals = np.zeros(k_max + 1, np.int64)
        sampled = np.zeros(k_max + 1, np.int64)
        for r0, r1 in row_strips(ds.height, step):
            a = read_rows(ds, r0, r1)
            cand = _valid(a, nodata) & (a >= 0) & (a <= k_max) & (a == np.floor(a))
            r, c = np.nonzero(cand)
            v = a[r, c].astype(np.int64)
            r = r + r0
            take = stream.uniform(r.size) < rate if r.size else np.zeros(0, bool)
            cls = take & (v >= 1)
            bg = take & (v == 0)
            totals += np.bincount(v[v >= 1], minlength=k_max + 1)[:k_max + 1]
            sampled += np.bincount(v[cls], minlength=k_max + 1)[:k_max + 1]
            parts["r"].append(r[cls])
            parts["c"].append(c[cls])
            parts["v"].append(v[cls])
            parts["br"].append(r[bg])
            parts["bc"].append(c[bg])
    totals[0] = sampled[0] = 0

    def cat(k: str) -> np.ndarray:
        return np.concatenate(parts[k]).astype(np.int64) if parts[k] else np.zeros(0, np.int64)
    return SampleSet(cat("r"), cat("c"), cat("v"), cat("br"), cat("bc"), k_max, totals, sampled)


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
