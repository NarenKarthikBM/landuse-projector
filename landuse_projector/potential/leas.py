"""Land expansion analysis strategy (LEAS) development potential."""
from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from landuse_projector.io.raster import Grid, RasterWriter, raster_info, read_raster, write_raster
from landuse_projector.outputs import PROGRESS_LOGGER, ClassNames, potential_name
from landuse_projector.potential.drivers import (
    DriverStack,
    WindowedDrivers,
    load_drivers,
    open_drivers,
    predict_features,
    train_features,
)
from landuse_projector.potential.forest import HardVoteForest
from landuse_projector.potential.gbm import BoostedModel
from landuse_projector.potential.sampling import (
    SampleSet,
    background_share,
    balance_rows,
    draw_int30,
    sample_map,
    sample_raster,
)
from landuse_projector.rng import UniformStream, make_stream

HP_NODATA = -9999.0
PREDICT_BLOCK_CELLS = 262_144   # cells per prediction block


@dataclass
class LEASParams:
    n_trees: int = 20
    mtry: int = 16
    sample_rate: float = 0.01
    threads: int = 8
    high_precision: bool = False
    rng: Literal["pcg64"] = "pcg64"
    seed: int = 0
    edge_offbyone: bool = True
    min_clamp_9998: bool = True
    model: Literal["forest", "gbm"] = "forest"
    learning_rate: float = 0.1    # gbm only
    max_leaf_nodes: int = 31      # gbm only


@dataclass
class LEASResult:
    band_paths: list[Path]        # predicted from the calibration drivers
    update_band_paths: list[Path]  # predicted with future drivers; empty without them
    rmse: np.ndarray
    oob_rmse: np.ndarray
    contributions: np.ndarray     # (K, J)
    positives: np.ndarray         # (K,) training positives per class
    negatives: np.ndarray         # (K,)
    drivers: list[str]            # driver file stems, column order
    driver_min: np.ndarray        # (J,)
    driver_max: np.ndarray        # (J,)
    driver_nodata: list[float | None]  # (J,) each driver's nodata, None where it has none
    log: list[str] = field(default_factory=list)

    @property
    def allocated_paths(self) -> list[Path]:
        """The bands allocation uses: the future ones when made, else the plain ones."""
        return self.update_band_paths or self.band_paths


def make_model(params: LEASParams, seed: int) -> HardVoteForest | BoostedModel:
    """An unfitted model for the parameters."""
    if params.model == "gbm":
        return BoostedModel(params.n_trees, params.mtry, seed, params.learning_rate,
                            params.max_leaf_nodes)
    return HardVoteForest(params.n_trees, params.mtry, seed, threads=params.threads)


def _g(x: float) -> str:
    """Format a float as .6g."""
    return format(float(x), ".6g")


def _draw_seed(stream: UniformStream) -> int:
    """A model seed from two stream draws."""
    return int(draw_int30(stream, 1)[0])


def _map_list(map_path) -> list[tuple[Path, float]]:
    if isinstance(map_path, (str, Path)):
        return [(Path(map_path), 1.0)]
    pairs = [(Path(p), float(w)) for p, w in map_path]
    if not pairs:
        raise ValueError("map_path list is empty")
    for p, w in pairs:
        if not (math.isfinite(w) and w > 0):
            raise ValueError(f"map weight must be finite and > 0, got {w} for {p}")
    return pairs


def _sample_maps(maps: list[tuple[Path, float]], rate: float,
                 stream: UniformStream, large: bool = False) -> tuple[Grid, SampleSet]:
    """Sample every map on the first map's grid and merge the samples (``large``: read in strips)."""
    top = max(w for _, w in maps)
    grid = None
    parts: list[SampleSet] = []
    for p, w in maps:
        if large:
            g = raster_info(p).grid
        else:
            r = read_raster(p)
            g = r.grid
        if grid is None:
            grid = g
        elif not g.same_as(grid):
            raise ValueError(f"map {p} is not on the grid of {maps[0][0]}")
        if large:
            parts.append(sample_raster(p, rate * w / top, stream))
        else:
            parts.append(sample_map(r.data, r.nodata, rate * w / top, stream))
    k = max(s.k_max for s in parts)

    def cat(name):
        return np.concatenate([getattr(s, name) for s in parts]).astype(np.int64)

    def per_class(name):
        out = np.zeros(k + 1, np.int64)
        for s in parts:
            a = getattr(s, name)
            out[:a.size] += a
        return out
    merged = SampleSet(cat("rows"), cat("cols"), cat("values"), cat("bg_rows"), cat("bg_cols"),
                       k, per_class("totals"), per_class("sampled"))
    return grid, merged


def _rmse(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2)))


def _contribution(model, X: np.ndarray, y: np.ndarray,
                  stream: UniformStream) -> tuple[float, np.ndarray, np.ndarray]:
    """RMSE_original, RMSE_noise per driver and Contribution per driver."""
    base = _rmse(model.predict_share(X), y)
    noise = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        Xn = X.copy()
        u = stream.uniform(X.shape[0]) - 0.5
        Xn[:, j] = np.clip(Xn[:, j] + u, 0.0, 1.0)
        noise[j] = _rmse(model.predict_share(Xn), y)
    d = noise - base
    total = d.sum()
    contrib = d / total if total != 0 else np.full(d.shape, np.nan)
    return base, noise, contrib


def _predict_bands(stack: DriverStack | WindowedDrivers, forests: list[HardVoteForest | BoostedModel],
                   use_future: bool, high_precision: bool,
                   shape: tuple[int, int]) -> list[np.ndarray]:
    """One (H, W) band per model."""
    h, w = shape
    if high_precision:
        bands = [np.full(h * w, HP_NODATA, np.float64) for _ in forests]
    else:
        bands = [np.zeros(h * w, np.uint8) for _ in forests]
    step = max(1, PREDICT_BLOCK_CELLS // max(w, 1))
    for r0 in range(0, h, step):
        r1 = min(h, r0 + step)
        X, valid = predict_features(stack, use_future, slice(r0, r1))
        idx = np.flatnonzero(valid) + r0 * w
        if idx.size == 0:
            continue
        Xv = X[valid]
        for band, model in zip(bands, forests, strict=True):
            p = model.predict_share(Xv)
            band[idx] = p if high_precision else np.trunc(254.0 * p + 1.0).astype(np.uint8)
    return [b.reshape(h, w) for b in bands]


def _write_bands(bands: list[np.ndarray], out_dir: Path, names: ClassNames, baseline: bool,
                 grid: Grid, high_precision: bool) -> list[Path]:
    dtype, nodata = ("float64", HP_NODATA) if high_precision else ("uint8", 0)
    return [write_raster(out_dir / potential_name(k, names, baseline), b, grid, dtype, nodata)
            for k, b in enumerate(bands, 1)]


def _predict_to_files(stack: WindowedDrivers, forests: list[HardVoteForest | BoostedModel],
                      use_future: bool, high_precision: bool, out_dir: Path, names: ClassNames,
                      baseline: bool, grid: Grid) -> list[Path]:
    """:func:`_predict_bands` then :func:`_write_bands`, one row block at a time."""
    h, w = grid.height, grid.width
    dtype, nodata = ("float64", HP_NODATA) if high_precision else ("uint8", 0)
    writers = [RasterWriter(out_dir / potential_name(k, names, baseline), grid, dtype, nodata)
               for k in range(1, len(forests) + 1)]
    try:
        step = max(1, PREDICT_BLOCK_CELLS // max(w, 1))
        for r0 in range(0, h, step):
            r1 = min(h, r0 + step)
            X, valid = predict_features(stack, use_future, slice(r0, r1))
            idx = np.flatnonzero(valid)
            Xv = X[valid]
            for wr, model in zip(writers, forests, strict=True):
                band = (np.full((r1 - r0) * w, HP_NODATA, np.float64) if high_precision
                        else np.zeros((r1 - r0) * w, np.uint8))
                if idx.size:
                    p = model.predict_share(Xv)
                    band[idx] = p if high_precision else np.trunc(254.0 * p + 1.0).astype(np.uint8)
                wr.write(r0, band.reshape(r1 - r0, w))
    finally:
        paths = [wr.close() for wr in writers]
        stack.release()
    return paths


def run_leas(map_path, driver_folder, out_dir: Path, params: LEASParams,
             future: dict[str, Path] | None = None, class_names: ClassNames = None,
             log: Callable[[str], None] | None = None, large: bool = False) -> LEASResult:
    """Fit and predict the development potential; writes only the potential rasters to ``out_dir``.

    Without ``future`` the bands are ``potential_<k>``. With ``future`` the bands from the
    calibration drivers are ``potential_baseline_<k>`` and the future ones ``potential_<k>``.
    ``large`` reads the maps and drivers block by block and never holds a full map; the outputs
    are the same.
    """
    lines: list[str] = []
    progress = logging.getLogger(PROGRESS_LOGGER)

    def say(msg: str) -> None:
        lines.append(msg)
        progress.info(msg)
        if log is not None:
            log(msg)

    out_dir = Path(out_dir)
    maps = _map_list(map_path)
    stream = make_stream(params.rng, params.seed)

    grid, s = _sample_maps(maps, params.sample_rate, stream, large)
    k_max = s.k_max
    if k_max < 1:
        raise ValueError("the LEAS map has no class cell")
    if k_max == 2 and s.sampled[1] == 0:
        raise NotImplementedError("a map with max 2 and no sample of value 1 is not supported")
    say(f"Sampling Number: {s.rows.size}")

    opener = open_drivers if large else load_drivers
    stack = opener(driver_folder, grid, future, params.edge_offbyone, params.min_clamp_9998)
    names = [p.name for p in stack.paths]
    nj = len(names)
    for j in range(nj):
        say(f" Result -> min max: {_g(stack.vmin[j])},{_g(stack.vmax[j])}")

    # Samples and background in one read of the drivers.
    n_s = s.rows.size
    X_all, inv_all, out_all = train_features(stack, np.concatenate([s.rows, s.bg_rows]),
                                             np.concatenate([s.cols, s.bg_cols]))
    X, invalid, outside = X_all[:n_s], inv_all[:n_s], out_all[:n_s]
    values = s.values.copy()
    values[outside] = 1
    keep = ~invalid
    X, values = X[keep], values[keep]
    say(f"Find and exclude invalid data: {int(invalid.sum())}")
    say(f"Valid data : {int(keep.sum())}")
    if values.size == 0:
        raise ValueError("no valid training sample")
    Xb, inv_b = X_all[n_s:], inv_all[n_s:]
    Xb = Xb[~inv_b]
    del X_all

    if params.mtry > nj:
        say(f"Warning: mtry ({params.mtry}) > number of features ({nj}) the program "
            f"automatally modified the mtry (mtry = {nj})")
        fit_params = dataclasses.replace(params, mtry=nj)
    else:
        fit_params = params

    train_sets = []     # (is_pos, idx) per class; the matrix is built when it is fitted
    positives = np.zeros(k_max, np.int64)
    negatives = np.zeros(k_max, np.int64)
    for k in range(1, k_max + 1):
        is_pos = values == k
        n_pos, n_neg = int(is_pos.sum()), int((~is_pos).sum())
        positives[k - 1], negatives[k - 1] = n_pos, n_neg
        say(f"Positive:{n_pos}")
        say(f"Negative:{n_neg}")
        if n_pos == 0:
            say(f"Warning!!!... can not find Land use type({k}) in the sampling set")
        idx = balance_rows(is_pos, n_neg, Xb.shape[0], stream)
        if background_share(n_pos, n_neg) == 0.5:
            say(f"Add a lot of Backgroud Points for Type {k}")
        else:
            say(f"Add some Backgroud Points for Type {k}")
        train_sets.append((is_pos, idx))

    def train_set(is_pos: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xk = X.copy()
        yk = is_pos.astype(np.int64)
        swap = idx >= 0
        Xk[swap] = Xb[idx[swap]]
        yk[swap] = 0
        return Xk, yk

    models = []
    rmse = np.empty(k_max)
    oob = np.empty(k_max)
    contrib = np.empty((k_max, nj))
    for k, (is_pos, idx) in enumerate(train_sets, 1):
        Xk, yk = train_set(is_pos, idx)
        model = make_model(fit_params, _draw_seed(stream)).fit(Xk, yk)
        models.append(model)
        rmse[k - 1], oob[k - 1] = model.rmse, model.oob_rmse
        say(f"Trees: {fit_params.n_trees} NVar(mtry):{fit_params.mtry}")
        say(f"Type {k - 1}")
        say(f"RMSE = {_g(model.rmse)}")
        say(f"OOB RMSE = {_g(model.oob_rmse)}")
        _, _, c = _contribution(model, Xk.astype(np.float64), yk, stream)
        contrib[k - 1] = c
        say("Contribution:, " + ",".join(_g(v) for v in c))
        del Xk, yk

    shape = (grid.height, grid.width)
    hp = params.high_precision
    future_on = bool(stack.future)
    if large:
        band_paths = _predict_to_files(stack, models, False, hp, out_dir, class_names, future_on,
                                       grid)
        update_paths = (_predict_to_files(stack, models, True, hp, out_dir, class_names, False,
                                          grid) if future_on else [])
        return _result(band_paths, update_paths, rmse, oob, contrib, positives, negatives, stack,
                       lines)
    band_paths = _write_bands(_predict_bands(stack, models, False, hp, shape), out_dir, class_names,
                              future_on, grid, hp)
    update_paths: list[Path] = []
    if future_on:
        update_paths = _write_bands(_predict_bands(stack, models, True, hp, shape), out_dir,
                                    class_names, False, grid, hp)
    return _result(band_paths, update_paths, rmse, oob, contrib, positives, negatives, stack,
                   lines)


def _result(band_paths, update_paths, rmse, oob, contrib, positives, negatives, stack,
            lines) -> LEASResult:
    return LEASResult(band_paths, update_paths, rmse, oob, contrib, positives, negatives,
                      [p.stem for p in stack.paths], np.asarray(stack.vmin, np.float64).copy(),
                      np.asarray(stack.vmax, np.float64).copy(), list(stack.nodata), lines)
