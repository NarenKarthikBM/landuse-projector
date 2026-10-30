"""Per-transition development potentials."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from landuse_projector.io.raster import is_nodata, read_raster, write_raster
from landuse_projector.outputs import ClassNames, pair_name
from landuse_projector.potential import leas
from landuse_projector.potential.drivers import load_drivers, train_features
from landuse_projector.potential.leas import HP_NODATA, LEASParams
from landuse_projector.prep.convert import low_byte

MIN_PAIR_SAMPLES = 10


@dataclass
class PairResult:
    paths: list[list[Path]]       # [i][j]: potential of moving from class i+1 to class j+1
    fits: list[dict]              # one row per pair, keys as in model/pair_fits.csv


class _Zero:
    """Stands in for an unfitted pair: potential 0."""

    def predict_share(self, X) -> np.ndarray:
        return np.zeros(np.asarray(X).shape[0])


def run_pair_potentials(t0_path, t1_path, driver_folder, out_dir: Path, params: LEASParams,
                        transition_matrix: list[list[int]], future: dict[str, Path] | None = None,
                        class_names: ClassNames = None) -> PairResult:
    """Fit one potential per allowed transition pair; writes only the rasters to ``out_dir``."""
    out_dir = Path(out_dir)
    n = len(transition_matrix)
    if n == 0 or any(len(row) != n for row in transition_matrix):
        raise ValueError("transition_matrix must be N x N")
    a, b = read_raster(t0_path), read_raster(t1_path)
    if not a.grid.same_as(b.grid):
        raise ValueError(f"{t1_path} is not on the grid of {t0_path}")
    grid = a.grid
    stack = load_drivers(driver_folder, grid, future, params.edge_offbyone, params.min_clamp_9998)
    nj = len(stack.paths)
    fit_params = dataclasses.replace(params, mtry=min(params.mtry, nj))

    def classes(r):
        nd = r.nodata
        if nd is not None and r.dtype == "uint8" and np.isfinite(nd):
            nd = int(low_byte(np.asarray(nd)))
        ok = ~is_nodata(r.data, nd) & (r.data >= 1) & (r.data <= n)
        return np.where(ok, r.data, 0).astype(np.int64), ok
    c0, ok0 = classes(a)
    c1, ok1 = classes(b)
    cand = ok0 & ok1
    gen = np.random.Generator(np.random.PCG64(params.seed))
    models: list = []
    fits: list[dict] = []
    for i in range(1, n + 1):
        from_i = cand & (c0 == i)
        for j in range(1, n + 1):
            pos = np.flatnonzero(from_i & (c1 == j))
            neg = np.flatnonzero(from_i & (c1 != j))
            allowed = transition_matrix[i - 1][j - 1] != 0
            m = min(pos.size, neg.size,
                    max(MIN_PAIR_SAMPLES, math.ceil(params.sample_rate * (pos.size + neg.size))))
            model = None
            if allowed and m >= MIN_PAIR_SAMPLES:
                model = _fit_pair(stack, gen, pos, neg, m, grid.width, fit_params)
            models.append(model if model is not None else _Zero())
            fitted = model is not None
            fits.append({"from_class": i, "to_class": j, "allowed": int(allowed),
                         "positives": int(pos.size), "negatives": int(neg.size),
                         "used": int(m) if fitted else 0, "fitted": int(fitted),
                         "rmse": float(model.rmse) if fitted else None})

    hp = params.high_precision
    bands = leas._predict_bands(stack, models, bool(stack.future), hp, (grid.height, grid.width))
    dtype, nodata = ("float64", HP_NODATA) if hp else ("uint8", 0)
    out: list[list[Path]] = []
    for i in range(n):
        out.append([write_raster(out_dir / pair_name(i + 1, j + 1, class_names), bands[i * n + j],
                                 grid, dtype, nodata) for j in range(n)])
    return PairResult(out, fits)


def _fit_pair(stack, gen, pos, neg, m, width, params):
    """Draw m positives and m negatives and fit; None when a side has no usable row."""
    cells = np.concatenate([gen.choice(pos, m, replace=False), gen.choice(neg, m, replace=False)])
    y = np.concatenate([np.ones(m, np.int64), np.zeros(m, np.int64)])
    seed = int(gen.integers(0, 2**31 - 1))
    X, invalid, outside = train_features(stack, cells // width, cells % width)
    keep = ~invalid & ~outside
    X, y = X[keep], y[keep]
    if not (y == 1).any() or not (y == 0).any():
        return None
    return leas.make_model(params, seed).fit(X, y)
