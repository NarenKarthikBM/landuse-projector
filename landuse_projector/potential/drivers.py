"""Driver rasters."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio

from landuse_projector.io.raster import (
    Grid,
    exact_minmax,
    is_nodata,
    raster_info,
    read_raster,
    read_rows,
    row_strips,
    strip_rows,
)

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

    def rows(self, j: int, r0: int, r1: int, use_future: bool = False) -> np.ndarray:
        """Raw float64 values of driver ``j`` in rows ``r0..r1``."""
        src = self.future[j] if use_future and j in self.future else self.data[j]
        return src[r0:r1]

    def values_at(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """(n, J) raw float64 values at the cells."""
        return self.data[:, rows, cols].T


@dataclass
class WindowedDrivers:
    """Drivers read from their files block by block; the same values as :class:`DriverStack`.

    ``future`` maps a driver index to its planned file. Nothing is held between calls.
    """
    paths: list[Path]
    grid: Grid
    nodata: list[float | None]
    vmin: np.ndarray
    vmax: np.ndarray
    cover: tuple[int, int]
    future: dict[int, Path] = field(default_factory=dict)
    strip: int = 0              # rows per strip; 0 = from STRIP_CELLS and the files' block height
    block_rows: int = 1

    def __post_init__(self) -> None:
        self._cache: dict[Path, tuple[int, int, np.ndarray]] = {}

    def _step(self) -> int:
        # At least one internal block tall, so each tile is decoded once.
        return self.strip or max(strip_rows(self.grid.width), self.block_rows)

    def rows(self, j: int, r0: int, r1: int, use_future: bool = False) -> np.ndarray:
        """Raw float64 values; whole strips are read and kept one per file, so consecutive row
        blocks decode every tile once."""
        path = self.future[j] if use_future and j in self.future else self.paths[j]
        hit = self._cache.get(path)
        if hit is None or not (hit[0] <= r0 and r1 <= hit[1]):
            s1 = min(self.grid.height, max(r1, r0 + self._step()))
            with rasterio.open(path) as ds:
                hit = (r0, s1, read_rows(ds, r0, s1))
            self._cache[path] = hit
        return hit[2][r0 - hit[0]:r1 - hit[0]].astype(np.float64)

    def release(self) -> None:
        """Drop the cached strips."""
        self._cache.clear()

    def values_at(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        cols = np.asarray(cols, np.int64)
        out = np.empty((rows.size, len(self.paths)), np.float64)
        if rows.size == 0:
            return out
        order = np.argsort(rows, kind="stable")
        rs = rows[order]
        step = self._step()
        dss = [rasterio.open(p) for p in self.paths]
        try:
            for r0, r1 in row_strips(self.grid.height, step):
                lo, hi = np.searchsorted(rs, [r0, r1])
                if lo == hi:
                    continue
                take = order[lo:hi]
                for j, ds in enumerate(dss):
                    block = read_rows(ds, r0, r1)
                    out[take, j] = block[rows[take] - r0, cols[take]]
        finally:
            for ds in dss:
                ds.close()
        return out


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


def _band_nodata(nodata: float | None, dtype: str) -> float | None:
    if nodata is not None and np.dtype(dtype).kind == "f" and np.isfinite(nodata):
        nodata = float(np.asarray(nodata).astype(dtype))
    return nodata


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


def _header(path: Path, grid: Grid, what: str) -> float | None:
    info = raster_info(path)
    if not info.grid.same_as(grid):
        raise ValueError(f"{what} {path} is not on the map grid")
    return _band_nodata(info.nodata, info.dtype)


def _streamed_minmax(path: Path, nodata: float | None, cover: tuple[int, int] | None,
                     strip: int) -> tuple[float, float]:
    """Min/max as :func:`_window_minmax` (``cover`` set) or ``exact_minmax`` (``cover`` None)."""
    lows, highs = [], []
    with rasterio.open(path) as ds:
        h = ds.height if cover is None else cover[0]
        for r0, r1 in row_strips(h, strip):
            a = read_rows(ds, r0, r1)
            if cover is None:
                v = a[~is_nodata(a, nodata)]
            else:
                a = a[:, :cover[1]].astype(np.float64)
                v = a[~is_nodata(a, nodata) & ~np.isnan(a)]
            if v.size:
                lows.append(v.min())
                highs.append(v.max())
    if not lows:
        if cover is None:
            raise ValueError("no valid cells")
        raise ValueError("driver has no valid cell in the covered window")
    if cover is None:      # exact_minmax: NaN propagates, values in the band's own type
        return np.min(np.array(lows)).item(), np.max(np.array(highs)).item()
    return float(min(lows)), float(max(highs))


def open_drivers(folder, grid: Grid, future: dict[str, Path] | None = None,
                 edge_offbyone: bool = True, min_clamp_9998: bool = True,
                 strip: int = 0) -> WindowedDrivers:
    """:func:`load_drivers` without holding the stack: the scales come from a streamed pass."""
    paths = list_drivers(folder)
    names = [p.name for p in paths]
    h, w = grid.height, grid.width
    cover = (h - 1, w - 1) if edge_offbyone else (h, w)
    step = strip or strip_rows(w)
    nodata = [_header(p, grid, "driver") for p in paths]
    block_rows = max(raster_info(p).block_rows for p in paths)
    planned: dict[int, Path] = {}
    planned_range: dict[int, tuple[float, float]] = {}
    for name, fp in (future or {}).items():
        if name not in names:
            raise ValueError(f"planned driver {name!r} is not in {folder}")
        j = names.index(name)
        fp = Path(fp)
        own_nd = _header(fp, grid, "planned driver")
        planned[j] = fp
        if not _same_nodata(own_nd, nodata[j]):
            warnings.warn(f"planned driver {fp.name} declares nodata {own_nd} but "
                          f"{names[j]} declares {nodata[j]}", stacklevel=2)
        planned_range[j] = _streamed_minmax(fp, own_nd, None, step)
    vmin = np.empty(len(paths))
    vmax = np.empty(len(paths))
    for j, p in enumerate(paths):
        lo, hi = _streamed_minmax(p, nodata[j], cover, step)
        if j in planned_range:
            lo, hi = min(lo, planned_range[j][0]), max(hi, planned_range[j][1])
        if min_clamp_9998 and lo < CLAMP_BELOW:
            lo = 0.0
        if hi == lo:
            warnings.warn(f"driver {names[j]} is constant; it scales to 0", stacklevel=2)
        vmin[j], vmax[j] = lo, hi
    return WindowedDrivers(paths, grid, nodata, vmin, vmax, cover, planned, strip,
                           min(block_rows, h))


def _scale(stack: DriverStack | WindowedDrivers, j: int, v: np.ndarray) -> np.ndarray:
    span = stack.vmax[j] - stack.vmin[j]
    if span == 0:
        return np.zeros(v.shape)
    # A huge fill (e.g. -1.7e308) over a span below 1 overflows to -inf; it is invalid or clipped to 0.
    with np.errstate(over="ignore"):
        return (v - stack.vmin[j]) / span


def train_features(stack: DriverStack | WindowedDrivers, rows, cols):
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
    vals = stack.values_at(ri, ci)
    for j in range(nj):
        v = vals[:, j]
        bad |= is_nodata(v, stack.nodata[j]) | ~((v >= stack.vmin[j]) & (v <= stack.vmax[j]))
        X[inside, j] = _scale(stack, j, v)
    invalid[inside] = bad
    X[invalid] = 0.0
    return X.astype(np.float32), invalid, outside


def predict_features(stack: DriverStack | WindowedDrivers, use_future: bool = False,
                     rows: slice | None = None):
    """Features (X, valid) for prediction, row-major, clipped to [0, 1]."""
    h, w = _shape(stack)
    rows = slice(None) if rows is None else rows
    nj = len(stack.paths)
    r_idx = np.arange(h)[rows]
    valid = np.zeros((r_idx.size, w), bool)
    valid[:, :stack.cover[1]] = (r_idx < stack.cover[0])[:, None]
    X = np.empty((r_idx.size * w, nj), np.float64)
    for j in range(nj):
        v = stack.rows(j, int(r_idx[0]), int(r_idx[-1]) + 1, use_future) if r_idx.size else \
            np.empty((0, w))
        # An undeclared NaN cell is invalid too, so no NaN reaches the model.
        valid &= ~is_nodata(v, stack.nodata[j]) & ~np.isnan(v)
        X[:, j] = np.clip(_scale(stack, j, v), 0.0, 1.0).ravel()
    valid = valid.ravel()
    X[~valid] = 0.0
    return X, valid


def _shape(stack: DriverStack | WindowedDrivers) -> tuple[int, int]:
    if isinstance(stack, WindowedDrivers):
        return stack.grid.height, stack.grid.width
    return stack.data.shape[1], stack.data.shape[2]
