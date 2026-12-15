"""Cellular allocation (CARS)."""
from __future__ import annotations

import logging
import math
import os
import shutil
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio

from landuse_projector.allocate.kernels import KernelConfig, cars_iteration
from landuse_projector.allocate.large_kernels import parallel_iteration, tiled_iteration
from landuse_projector.io.raster import (
    RasterWriter,
    exact_minmax,
    is_nodata,
    raster_info,
    read_raster,
    read_rows,
    row_strips,
    strip_rows,
    write_raster,
)
from landuse_projector.outputs import PROGRESS_LOGGER, simulated_name
from landuse_projector.prep.convert import low_byte

StopReason = Literal["deviation_zero", "deviation_unchanged", "five_rises", "max_iterations"]


@dataclass(kw_only=True)
class CARSParams:
    neighborhood: int = 3
    patch_decay: float = 1.0
    expansion_coef: float = 0.01
    seed_fraction: float = 0.0001
    threads: int = 8
    neighborhood_weights: list[float]
    transition_matrix: list[list[float]]
    demand: list[list[int]]
    dev_type: int = 0
    dev_weight: float = 0.0
    seed: int = 0
    threshold_initial: float = 0.95
    iterations_of_freedom: int = 1
    trade: bool = False
    max_iterations: int = 10000
    uniform15: bool = True
    normal_sd: float = 0.001
    peak_test: Literal["first8_of_window", "ring8"] = "first8_of_window"
    prob_nodata_class1_only: bool = True

    def __post_init__(self) -> None:
        n = int(self.neighborhood)
        if n == 1:
            raise ValueError("neighborhood 1 has no neighbours")
        if n < 1:
            n = 3
        elif n % 2 == 0:
            n += 1
        self.neighborhood = n
        if self.peak_test not in ("first8_of_window", "ring8"):
            raise ValueError(f"unknown peak_test {self.peak_test!r}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be at least 1, got {self.max_iterations}")
        if self.threads < 1:
            raise ValueError(f"threads must be at least 1, got {self.threads}")


@dataclass
class IterationState:
    stage: int             # 1-based demand row
    iteration: int         # within the stage, from 1
    counts: list[int]
    demand: list[int]
    deviation: int         # sum |demand - counts| after the iteration
    map: np.ndarray        # read-only live view of the working map


@dataclass
class StageResult:
    label: int
    path: Path
    iterations: int
    stop_reason: StopReason
    counts: list[int]
    demand: list[int]
    tally: np.ndarray      # int64 (N, N)


@dataclass
class CARSResult:
    stages: list[StageResult]
    log: list[str]


def _g(x: float) -> str:
    return format(float(x), ".6g")


def gather_pairs(P4: np.ndarray, cur: np.ndarray, lulc_min: int, lulc_max: int,
                 out: np.ndarray) -> None:
    """Gather per-pair potentials for the current classes into out."""
    idx = cur.astype(np.int64) - 1
    idx[(cur < lulc_min) | (cur > lulc_max)] = 0
    out[...] = np.take_along_axis(P4, idx[None, None], axis=0)[0]


def _is_path(x) -> bool:
    return isinstance(x, (str, os.PathLike))


def _read_band(path, grid):
    r = read_raster(path)
    if not r.grid.same_as(grid):
        raise ValueError(f"{path}: potential is not on the start map's grid")
    if r.dtype not in ("uint8", "float64"):
        raise ValueError(f"{path}: potentials must be uint8 or float64, got {r.dtype}")
    return r


def _load_potentials(potential_paths, n: int, grid, class1_only: bool):
    """Read the bands; returns (P float64 (N, H, W) or (N, N, H, W), nodata mask, pair flag)."""
    bad = ValueError(f"expected {n} potential paths (or {n} rows of {n} for pairs)")
    if _is_path(potential_paths) or not isinstance(potential_paths, Sequence):
        raise bad
    items = list(potential_paths)
    if len(items) == n and all(_is_path(x) for x in items):
        pair, rows = False, [items]
    elif (len(items) == n
          and all(isinstance(x, Sequence) and not _is_path(x) and len(x) == n for x in items)
          and all(_is_path(q) for x in items for q in x)):
        pair, rows = True, [list(x) for x in items]
    else:
        raise bad
    rasters = [[_read_band(q, grid) for q in row] for row in rows]
    flat = [r for row in rasters for r in row]
    dtypes = {r.dtype for r in flat}
    if len(dtypes) != 1:
        raise ValueError(f"potentials must share one dtype, got {sorted(dtypes)}")
    nodata = flat[-1].nodata
    tested = [row[0] for row in rasters] if (pair and class1_only) else (
        [rasters[0][0]] if class1_only else flat)
    mask = np.zeros(flat[0].data.shape, bool)
    if nodata is not None:
        for r in tested:
            mask |= is_nodata(r.data, nodata)
    byte = flat[0].dtype == "uint8"

    def conv(a):
        return (a.astype(np.float64) - 1.0) / 254.0 if byte else a.astype(np.float64)

    if pair:
        P = np.stack([np.stack([conv(r.data) for r in row]) for row in rasters])
    else:
        P = np.stack([conv(r.data) for r in rasters[0]])
    return P, mask, pair


def _seed_for(seed: int, iteration: int) -> int:
    s = np.random.SeedSequence([int(seed) % 2**64, iteration]).generate_state(1, np.uint64)[0]
    return int(s) & (2**63 - 1)


def _band_items(potential_paths, n: int):
    """``(pair, rows)`` of the potential paths (N, or N rows of N)."""
    bad = ValueError(f"expected {n} potential paths (or {n} rows of {n} for pairs)")
    if _is_path(potential_paths) or not isinstance(potential_paths, Sequence):
        raise bad
    items = list(potential_paths)
    if len(items) == n and all(_is_path(x) for x in items):
        return False, [items]
    if (len(items) == n
            and all(isinstance(x, Sequence) and not _is_path(x) and len(x) == n for x in items)
            and all(_is_path(q) for x in items for q in x)):
        return True, [list(x) for x in items]
    raise bad


class _Scratch:
    """Memory-mapped arrays in a scratch folder, removed on close."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def array(self, name: str, shape, dtype) -> np.ndarray:
        return np.lib.format.open_memmap(self.folder / f"{name}.npy", mode="w+", dtype=dtype,
                                         shape=tuple(shape))

    def close(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)


def _copy_band(path, out: np.ndarray, grid, step: int) -> None:
    with rasterio.open(path) as ds:
        if not raster_info(path).grid.same_as(grid):
            raise ValueError(f"{path}: potential is not on the start map's grid")
        for r0, r1 in row_strips(grid.height, step):
            out[r0:r1] = read_rows(ds, r0, r1)


def _strip_minmax(mm: np.ndarray, nodata, step: int) -> tuple[float, float]:
    lo = hi = None
    for r0, r1 in row_strips(mm.shape[0], step):
        a = mm[r0:r1]
        v = a[~is_nodata(a, nodata)]
        if v.size:
            lo = v.min() if lo is None else min(lo, v.min())
            hi = v.max() if hi is None else max(hi, v.max())
    if lo is None:
        raise ValueError("no valid cells")
    return lo.item(), hi.item()


def _load_large(potential_paths, n: int, grid, class1_only: bool, sc: _Scratch, step: int):
    """:func:`_load_potentials` into memory-mapped arrays: ``P`` is ``(R, N, H, W)`` in the
    bands' own type (R = 1, or N for a pair stack); returns (P, nodata mask, pair, byte)."""
    pair, rows = _band_items(potential_paths, n)
    infos = [[raster_info(q) for q in row] for row in rows]
    for row, irow in zip(rows, infos, strict=True):
        for q, i in zip(row, irow, strict=True):
            if not i.grid.same_as(grid):
                raise ValueError(f"{q}: potential is not on the start map's grid")
            if i.dtype not in ("uint8", "float64"):
                raise ValueError(f"{q}: potentials must be uint8 or float64, got {i.dtype}")
    dtypes = {i.dtype for irow in infos for i in irow}
    if len(dtypes) != 1:
        raise ValueError(f"potentials must share one dtype, got {sorted(dtypes)}")
    dtype = dtypes.pop()
    nodata = infos[-1][-1].nodata
    h, w = grid.height, grid.width
    P = sc.array("potential", (len(rows), n, h, w), dtype)
    for i, row in enumerate(rows):
        for k, q in enumerate(row):
            _copy_band(q, P[i, k], grid, step)
    if pair and class1_only:
        tested = [(i, 0) for i in range(len(rows))]
    elif class1_only:
        tested = [(0, 0)]
    else:
        tested = [(i, k) for i in range(len(rows)) for k in range(n)]
    mask = sc.array("prob_nodata", (h, w), np.bool_)
    for r0, r1 in row_strips(h, step):
        m = np.zeros((r1 - r0, w), bool)
        if nodata is not None:
            for i, k in tested:
                m |= is_nodata(P[i, k, r0:r1], nodata)
        mask[r0:r1] = m
    return P, mask, pair, dtype == "uint8"


def run_cars(start_path, potential_paths: Sequence[Path] | Sequence[Sequence[Path]], out_dir: Path,
             params: CARSParams, constraint_path=None,
             log: Callable[[str], None] | None = None,
             on_iteration: Callable[[IterationState], None] | None = None,
             large: bool = False, scratch: Path | None = None, tile: int = 512) -> CARSResult:
    """Run the allocation for every demand row; writes ``out_dir/simulated_<stage>.tif`` only.

    ``large`` keeps the maps and potentials in memory-mapped files under ``scratch`` (default
    ``out_dir/_scratch``, removed at the end) and visits the map tile by tile (``tile`` cells a
    side): on one thread with ``params.threads == 1``, else tiles in parallel batches (propose,
    then accept). Results are statistically equivalent to the in-memory path, not identical.
    """
    if large:
        sc = _Scratch(Path(scratch) if scratch is not None else Path(out_dir) / "_scratch")
        try:
            return _run(start_path, potential_paths, out_dir, params, constraint_path, log,
                        on_iteration, sc, tile)
        finally:
            sc.close()
    return _run(start_path, potential_paths, out_dir, params, constraint_path, log, on_iteration,
                None, tile)


def _run(start_path, potential_paths, out_dir, params: CARSParams, constraint_path, log,
         on_iteration, sc: _Scratch | None, tile: int) -> CARSResult:
    lines: list[str] = []
    progress = logging.getLogger(PROGRESS_LOGGER)

    def say(msg: str) -> None:
        lines.append(msg)
        progress.info(msg)
        if log is not None:
            log(msg)

    out_dir = Path(out_dir)
    large = sc is not None
    if large:
        info = raster_info(start_path)
        grid, nd, start_dtype = info.grid, info.nodata, info.dtype
    else:
        start = read_raster(start_path)
        grid, nd, start_dtype = start.grid, start.nodata, start.dtype
    if start_dtype != "uint8":
        raise ValueError(f"{start_path}: the start map must be uint8, got {start_dtype}")
    valid_nd = None if nd is None or not math.isfinite(nd) else int(low_byte(np.asarray(nd)))
    step = strip_rows(grid.width)
    if large:
        cur = sc.array("cur", (grid.height, grid.width), np.uint8)
        _copy_band(start_path, cur, grid, step)
        lo, hi = _strip_minmax(cur, valid_nd, step)
    else:
        lo, hi = exact_minmax(start.data, valid_nd)
    lulc_min, n = int(lo), int(hi)
    if lulc_min < 1:
        raise ValueError(f"{start_path}: class 0 is not allowed (exact min {lulc_min})")
    lulc_nodata = 255 if nd is None or not math.isfinite(nd) or nd < 0 else int(nd)
    p = params
    if not 0 <= p.dev_type <= n:
        raise ValueError(f"dev_type {p.dev_type} is not 0 (off) or a class 1 to {n}")
    if len(p.neighborhood_weights) != n:
        raise ValueError(f"need {n} neighborhood weights, got {len(p.neighborhood_weights)}")
    if len(p.transition_matrix) != n or any(len(r) != n for r in p.transition_matrix):
        raise ValueError(f"the transition matrix must be {n} x {n}")
    if len(p.demand) < 1 or any(len(r) != n for r in p.demand):
        raise ValueError(f"need at least one demand row of {n} counts")
    if large:
        P_in, prob_nodata, pair, byte = _load_large(potential_paths, n, grid,
                                                    p.prob_nodata_class1_only, sc, step)
    else:
        P_in, prob_nodata, pair = _load_potentials(potential_paths, n, grid,
                                                   p.prob_nodata_class1_only)
    policy = np.ones((1, 1) if large else start.data.shape, np.uint8)
    policy_nodata = -1
    if constraint_path is not None:
        ci = raster_info(constraint_path)
        if ci.dtype != "uint8" or not ci.grid.same_as(grid):
            raise ValueError(f"{constraint_path}: the constraint must be uint8 on the start grid")
        if large:
            policy = sc.array("policy", (grid.height, grid.width), np.uint8)
            _copy_band(constraint_path, policy, grid, step)
        else:
            policy = read_raster(constraint_path).data
        if ci.nodata is not None and math.isfinite(ci.nodata) and 0 <= ci.nodata <= 255:
            policy_nodata = int(ci.nodata)

    if large:
        nxt = sc.array("nxt", cur.shape, np.uint8)
        P = None
        threads = int(p.threads)
        if threads > 1:
            import numba
            numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        arrays = [a.view(np.ndarray) for a in (cur, nxt)]
        cur, nxt = arrays
        P_k = P_in.view(np.ndarray)
        prob_k = prob_nodata.view(np.ndarray)
        policy = policy.view(np.ndarray)
    else:
        cur = start.data.copy()
        nxt = np.empty_like(cur)
        P = np.empty((n,) + cur.shape) if pair else P_in

    def count(a: np.ndarray) -> np.ndarray:
        if large:
            out = np.zeros(n, np.int64)
            for r0, r1 in row_strips(a.shape[0], step):
                out += np.bincount(a[r0:r1].ravel(), minlength=n + 1)[1:n + 1]
            return out
        return np.bincount(a.ravel(), minlength=n + 1)[1:n + 1].astype(np.int64)

    counts = count(cur)
    seed_cap = float(p.seed_fraction) * float(counts.sum())
    w = np.asarray(p.neighborhood_weights, np.float64).copy()
    TM = np.asarray(p.transition_matrix, np.float32)
    D = np.ones(n)
    theta = float(p.threshold_initial)
    delta = float(p.patch_decay)
    gi = 0
    dev_prev = 0
    dev_init: int | None = None
    stages: list[StageResult] = []
    for y, row in enumerate(p.demand):
        label = y + 1
        demand = np.asarray(row, np.int64)
        counts = count(cur)
        start_counts = counts.copy()
        if y > 0:
            D[counts == np.asarray(p.demand[y - 1], np.int64)] = 1.0
        gap0 = demand - counts
        tally = np.zeros((n, n), np.int64)
        seeds_used = np.zeros(1, np.int64)
        rises = 0
        it = 0
        say(f"Year: {y}")
        while True:
            gap = demand - counts
            dev = int(np.abs(gap).sum())
            x, yv = np.abs(gap0).astype(np.float64), np.abs(gap).astype(np.float64)
            ratio = (np.maximum(x, yv) + 1.0) / (np.minimum(x, yv) + 1.0)
            D = np.where(gap0 > 0, D * ratio, np.where(gap0 < 0, D / ratio, D))
            D = D / D.max()
            if dev_init is None:
                dev_init = dev
            step = 0.1 * dev_init if y == 0 else 0.0
            d = dev_prev - dev
            if d < step:
                theta *= delta
                if gi >= 1:
                    w[gap < 0] *= delta
            if d < 0:
                rises += 1
                if gi >= 1:
                    w[gap < 0] *= delta
            say(f"Deviation: {dev} , dDeviation:{d} , Threhold:{_g(theta)}")
            reason: StopReason | None = None
            if dev == 0:
                reason = "deviation_zero"
            elif dev == dev_prev:
                reason = "deviation_unchanged"
            elif rises >= 5:
                reason = "five_rises"
            elif it >= p.max_iterations:
                reason = "max_iterations"
                warnings.warn(f"stage {label} stopped at max_iterations ({p.max_iterations}) "
                              "before meeting demand", RuntimeWarning, stacklevel=2)
            dev_prev = dev
            if reason is not None:
                break
            if pair and not large:
                gather_pairs(P_in, cur, lulc_min, n, P)
            cfg = KernelConfig(
                n=int(p.neighborhood), theta=float(theta), mu=float(p.expansion_coef),
                seed_cap=seed_cap, iteration=int(gi), free_after=int(p.iterations_of_freedom),
                dev_type=int(p.dev_type), dev_weight=float(p.dev_weight), lulc_min=lulc_min,
                lulc_max=n, lulc_nodata=lulc_nodata, has_policy=constraint_path is not None,
                policy_nodata=policy_nodata, uniform15=bool(p.uniform15),
                normal_sd=float(p.normal_sd), ring8=p.peak_test == "ring8",
                rng_seed=_seed_for(p.seed, gi), trade=bool(p.trade))
            if not large:
                cars_iteration(cur, nxt, P, prob_nodata, policy, counts, demand, gap0, D, w, TM,
                               seeds_used, tally, cfg)
            elif threads == 1:
                tiled_iteration(cur, nxt, P_k, pair, byte, prob_k, policy, counts, demand, gap0,
                                D, w, TM, seeds_used, tally, cfg, int(tile))
            else:
                parallel_iteration(cur, nxt, P_k, pair, byte, prob_k, policy, counts, demand,
                                   gap0, D, w, TM, seeds_used, tally, cfg, int(tile),
                                   max(1, 4 * threads))
            cur, nxt = nxt, cur
            gi += 1
            it += 1
            say(f"Count Pixel: {gi} - {' '.join(str(int(v)) for v in counts)}  / Inertia: "
                f"{' '.join(_g(v) for v in D)}")
            if on_iteration is not None:
                view = cur.view()
                view.flags.writeable = False
                on_iteration(IterationState(
                    stage=label, iteration=it, counts=[int(v) for v in counts],
                    demand=[int(v) for v in demand],
                    deviation=int(np.abs(demand - counts).sum()), map=view))
        if large:
            with RasterWriter(out_dir / simulated_name(label), grid, "uint8", lulc_nodata) as wr:
                for r0, r1 in row_strips(grid.height, step):
                    out = cur[r0:r1].copy()
                    out[(out < lulc_min) | (out > n)] = lulc_nodata
                    wr.write(r0, out)
            path = wr.path
        else:
            out = cur.copy()
            out[(out < lulc_min) | (out > n)] = lulc_nodata
            path = write_raster(out_dir / simulated_name(label), out, grid, "uint8", lulc_nodata)
        full = tally.copy()
        for i in range(n):
            full[i, i] = max(0, int(start_counts[i]) - int(tally[i].sum() - tally[i, i]))
        stages.append(StageResult(label=label, path=Path(path), iterations=it, stop_reason=reason,
                                  counts=[int(v) for v in counts], demand=[int(v) for v in demand],
                                  tally=full))
    return CARSResult(stages=stages, log=lines)
