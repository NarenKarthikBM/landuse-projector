"""Driver rasters."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from landuse_projector.io.raster import Grid, exact_minmax, is_nodata, read_raster

CLAMP_BELOW = -9998.0


@dataclass
class DriverStack:
    paths: list[Path]
    data: np.ndarray            # (J, H, W) float64 raw values
    nodata: list[float | None]
    vmin: np.ndarray
    vmax: np.ndarray
    cover: tuple[int, int]      # (rows, cols) of the covered window
    future: dict[int, np.ndarray] = field(default_factory=dict)   # driver index -> raw values


def list_drivers(folder) -> list[Path]:
    """Driver files in a folder: names ending in .tif (any case), sorted in upper case."""
    found = []
    for p in Path(folder).iterdir():
        if not p.is_file() or not p.name.lower().endswith(".tif"):
            continue
        if p.name.startswith("."):
            warnings.warn(f"skipping hidden driver file {p.name}", stacklevel=2)
            continue
        found.append(p)
    if not found:
        raise ValueError(f"no .tif driver in {folder}")
    return sorted(found, key=lambda p: (p.name.upper(), p.name))


def _read(path: Path, grid: Grid, what: str) -> tuple[np.ndarray, float | None]:
    """Band 1 as float64 and its nodata as the band stores it."""
    r = read_raster(path)
    if not r.grid.same_as(grid):
        raise ValueError(f"{what} {path} is not on the map grid")
    nodata = r.nodata
    if nodata is not None and r.data.dtype.kind == "f" and np.isfinite(nodata):
        # Compare nodata as the band stores it: float32(-3.4e38) != the double -3.4e38.
        nodata = float(np.asarray(nodata).astype(r.data.dtype))
    return r.data.astype(np.float64), nodata


def _same_nodata(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return a == b or (np.isnan(a) and np.isnan(b))


def _window_minmax(a: np.ndarray, nodata: float | None) -> tuple[float, float]:
    ok = ~is_nodata(a, nodata) & ~np.isnan(a)
    if not ok.any():
        raise ValueError("driver has no valid cell in the covered window")
    v = a[ok]
    return float(v.min()), float(v.max())


def load_drivers(folder, grid: Grid, future: dict[str, Path] | None = None,
                 edge_offbyone: bool = True,
                 min_clamp_9998: bool = True) -> DriverStack:
    """Load the drivers on a grid and set each driver's scale."""
    paths = list_drivers(folder)
    names = [p.name for p in paths]
    h, w = grid.height, grid.width
    cover = (h - 1, w - 1) if edge_offbyone else (h, w)
    data = np.empty((len(paths), h, w), np.float64)
    nodata: list[float | None] = []
    for j, p in enumerate(paths):
        data[j], nd = _read(p, grid, "driver")
        nodata.append(nd)
    planned: dict[int, np.ndarray] = {}
    planned_range: dict[int, tuple[float, float]] = {}
    for name, fp in (future or {}).items():
        if name not in names:
            raise ValueError(f"planned driver {name!r} is not in {folder}")
        j = names.index(name)
        arr, own_nd = _read(Path(fp), grid, "planned driver")
        planned[j] = arr
        if not _same_nodata(own_nd, nodata[j]):
            warnings.warn(f"planned driver {Path(fp).name} declares nodata {own_nd} but "
                          f"{names[j]} declares {nodata[j]}", stacklevel=2)
        planned_range[j] = exact_minmax(arr, own_nd)
    vmin = np.empty(len(paths))
    vmax = np.empty(len(paths))
    for j in range(len(paths)):
        lo, hi = _window_minmax(data[j, :cover[0], :cover[1]], nodata[j])
        if j in planned_range:
            lo, hi = min(lo, planned_range[j][0]), max(hi, planned_range[j][1])
        if min_clamp_9998 and lo < CLAMP_BELOW:
            lo = 0.0
        if hi == lo:
            warnings.warn(f"driver {names[j]} is constant; it scales to 0", stacklevel=2)
        vmin[j], vmax[j] = lo, hi
    return DriverStack(paths, data, nodata, vmin, vmax, cover, planned)


def _scale(stack: DriverStack, j: int, v: np.ndarray) -> np.ndarray:
    span = stack.vmax[j] - stack.vmin[j]
    if span == 0:
        return np.zeros(v.shape)
    # A huge fill (e.g. -1.7e308) over a span below 1 overflows to -inf; it is invalid or clipped to 0.
    with np.errstate(over="ignore"):
        return (v - stack.vmin[j]) / span


def train_features(stack: DriverStack, rows, cols):
    """Features (X, invalid, outside) at training cells.

    Cells outside the covered window keep zero features and are never invalid.
    """
    rows = np.asarray(rows, np.int64)
    cols = np.asarray(cols, np.int64)
    n, nj = rows.size, len(stack.paths)
    outside = (rows >= stack.cover[0]) | (cols >= stack.cover[1])
    invalid = np.zeros(n, bool)
    X = np.zeros((n, nj), np.float64)
    inside = ~outside
    ri, ci = rows[inside], cols[inside]
    bad = np.zeros(ri.size, bool)
    for j in range(nj):
        v = stack.data[j, ri, ci]
        bad |= is_nodata(v, stack.nodata[j]) | ~((v >= stack.vmin[j]) & (v <= stack.vmax[j]))
        X[inside, j] = _scale(stack, j, v)
    invalid[inside] = bad
    X[invalid] = 0.0
    return X.astype(np.float32), invalid, outside


def predict_features(stack: DriverStack, use_future: bool = False,
                     rows: slice | None = None):
    """Features (X, valid) for prediction, row-major, clipped to [0, 1]."""
    rows = slice(None) if rows is None else rows
    nj, h, w = stack.data.shape
    r_idx = np.arange(h)[rows]
    valid = np.zeros((r_idx.size, w), bool)
    valid[:, :stack.cover[1]] = (r_idx < stack.cover[0])[:, None]
    X = np.empty((r_idx.size * w, nj), np.float64)
    for j in range(nj):
        src = stack.future[j] if use_future and j in stack.future else stack.data[j]
        v = src[rows]
        # An undeclared NaN cell is invalid too, so no NaN reaches the model.
        valid &= ~is_nodata(v, stack.nodata[j]) & ~np.isnan(v)
        X[:, j] = np.clip(_scale(stack, j, v), 0.0, 1.0).ravel()
    valid = valid.ravel()
    X[~valid] = 0.0
    return X, valid
