"""Rescaling of potential bands."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from landuse_projector.io.raster import Grid, is_nodata, read_raster, write_raster
from landuse_projector.outputs import ClassNames, pair_name, potential_name

RESCALE_NODATA = -9999.0
LEVELS = np.linspace(0.0, 1.0, 1001)


def _read_band(path: Path) -> tuple[np.ndarray, np.ndarray, Grid]:
    """Values as float64 and the valid mask, read as CARS reads a band."""
    r = read_raster(path)
    bad = is_nodata(r.data, r.nodata)
    v = r.data.astype(np.float64)
    if r.data.dtype == np.uint8:
        v = (v - 1.0) / 254.0
    return v, ~bad & np.isfinite(v), r.grid


def _avg_rank(x: np.ndarray) -> np.ndarray:
    """Average rank from 1, ties sharing their mean rank."""
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return ((end - counts + 1 + end) / 2.0)[inv]


def _flatten(bands) -> list[Path]:
    return [Path(b) for row in bands for b in row] if bands and isinstance(bands[0], (list, tuple)) \
        else [Path(b) for b in bands]


def rescale_bands(bands, mode: Literal["rank", "quantile"], out_dir: Path,
                  class_names: ClassNames = None):
    """Rescale bands onto one scale; returns the same nesting of new paths.

    Writes ``potential_<k>`` (or ``potential_<i>_to_<j>``) in ``out_dir``. Every input is read
    before any output is written, so an output may replace its input.
    """
    if mode not in ("rank", "quantile"):
        raise ValueError(f"rescale mode must be 'rank' or 'quantile', got {mode!r}")
    nested = bool(bands) and isinstance(bands[0], (list, tuple))
    paths = _flatten(bands)
    data = [_read_band(p) for p in paths]

    def spread(v, ok):
        return bool(ok.any()) and v[ok].max() > v[ok].min()

    ref = None
    if mode == "quantile":
        curves = [np.quantile(v[ok], LEVELS) for v, ok, _ in data if spread(v, ok)]
        ref = np.mean(curves, axis=0) if curves else None

    out_dir = Path(out_dir)
    if nested:
        names = [pair_name(i, j, class_names)
                 for i, row in enumerate(bands, 1) for j, _ in enumerate(row, 1)]
    else:
        names = [potential_name(k, class_names) for k, _ in enumerate(paths, 1)]
    written = []
    for (v, ok, grid), name in zip(data, names, strict=True):
        res = np.full(v.shape, RESCALE_NODATA)
        if not spread(v, ok):
            res[ok] = v[ok]
        else:
            rank = _avg_rank(v[ok])
            n = rank.size
            res[ok] = rank / n if mode == "rank" else np.interp((rank - 0.5) / n, LEVELS, ref)
        written.append(write_raster(out_dir / name, res, grid, "float64", RESCALE_NODATA))
    if not nested:
        return written
    it = iter(written)
    return [[next(it) for _ in row] for row in bands]
