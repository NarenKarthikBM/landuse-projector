"""Probability of occurrence of every class from a neural network.

One network for all classes: the inputs are the drivers (scaled to [0, 1] by each driver's min and
max, then standardised), one hidden layer of tanh units, and a softmax output with one unit per
class, so a cell's probabilities sum to 1. It is fitted by L-BFGS with a small weight decay on a
sample of cells of a land-use map, and predicts every valid cell.

Sampling: ``random`` takes ``sample_rate`` of the valid cells at random (class shares follow the
map); ``uniform`` takes the same number from every class (``sample_rate`` x valid cells / N each,
or all of a smaller class).
"""
from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from landuse_projector.io.raster import read_raster, write_raster
from landuse_projector.outputs import PROGRESS_LOGGER, ClassNames, potential_name
from landuse_projector.potential.drivers import load_drivers, predict_features
from landuse_projector.potential.leas import HP_NODATA, PREDICT_BLOCK_CELLS
from landuse_projector.prep.convert import low_byte

__all__ = ["ANNParams", "ANNResult", "run_ann"]


@dataclass
class ANNParams:
    hidden: int = 12
    sample_rate: float = 0.02
    sampling: Literal["random", "uniform"] = "random"
    decay: float = 1e-6
    max_iter: int = 1000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.hidden < 1:
            raise ValueError(f"hidden must be at least 1, got {self.hidden}")
        if not 0 < self.sample_rate <= 1:
            raise ValueError(f"sample_rate must be in (0, 1], got {self.sample_rate}")
        if self.sampling not in ("random", "uniform"):
            raise ValueError(f"unknown sampling {self.sampling!r}")


@dataclass
class ANNResult:
    band_paths: list[Path]
    samples: np.ndarray           # (N,) training cells per class
    accuracy: float               # share of training cells whose most probable class is right
    rmse: float                   # RMS error of the probabilities against the one-hot classes
    iterations: int
    converged: bool
    drivers: list[str]            # driver file stems, input order
    log: list[str] = field(default_factory=list)


def _class_map(map_path, n_classes: int) -> tuple[np.ndarray, np.ndarray, object]:
    r = read_raster(map_path)
    lulc = r.data
    valid = (lulc >= 1) & (lulc <= n_classes)
    if r.nodata is not None and math.isfinite(r.nodata):
        nd = int(low_byte(np.asarray(r.nodata))) if lulc.dtype == np.uint8 else r.nodata
        valid &= lulc != nd
    return lulc, valid, r.grid


def _draw(cls: np.ndarray, n_classes: int, params: ANNParams,
          rng: np.random.Generator) -> np.ndarray:
    """Indices into ``cls`` (the candidate cells' classes) of the training sample."""
    total = cls.size
    want = max(1, int(round(params.sample_rate * total)))
    if params.sampling == "random":
        return np.sort(rng.choice(total, size=min(want, total), replace=False))
    per = math.ceil(want / n_classes)
    picks = []
    for k in range(1, n_classes + 1):
        idx = np.flatnonzero(cls == k)
        if idx.size:
            picks.append(rng.choice(idx, size=min(per, idx.size), replace=False))
    return np.sort(np.concatenate(picks))


def run_ann(map_path, driver_folder, out_dir: Path, params: ANNParams, n_classes: int,
            class_names: ClassNames = None,
            log: Callable[[str], None] | None = None) -> ANNResult:
    """Fit the network on ``map_path`` and write one ``potential_<k>`` band per class (float64 in
    [0, 1], nodata -9999 where the map or a driver has no data)."""
    lines: list[str] = []
    progress = logging.getLogger(PROGRESS_LOGGER)

    def say(msg: str) -> None:
        lines.append(msg)
        progress.info(msg)
        if log is not None:
            log(msg)

    out_dir = Path(out_dir)
    lulc, land_ok, grid = _class_map(map_path, n_classes)
    stack = load_drivers(driver_folder, grid, edge_offbyone=False, min_clamp_9998=False)
    names = [p.stem for p in stack.paths]
    h, w = grid.height, grid.width

    # Cells with a class and every driver: the candidates for training and the cells predicted.
    rows_per = max(1, PREDICT_BLOCK_CELLS // max(w, 1))
    blocks = [(r0, min(h, r0 + rows_per)) for r0 in range(0, h, rows_per)]
    ok = np.zeros(h * w, bool)
    for r0, r1 in blocks:
        _, vb = predict_features(stack, rows=slice(r0, r1))
        ok[r0 * w:r1 * w] = vb & land_ok[r0:r1].ravel()
    cand = np.flatnonzero(ok)
    if cand.size == 0:
        raise ValueError(f"{map_path}: no cell has both a class and every driver")
    cls = lulc.ravel()[cand].astype(np.int64)
    rng = np.random.default_rng(params.seed)
    take = _draw(cls, n_classes, params, rng)
    picked, y = cand[take], cls[take]
    X = np.empty((picked.size, len(names)), np.float64)
    for r0, r1 in blocks:
        lo, hi = np.searchsorted(picked, [r0 * w, r1 * w])
        if lo < hi:
            Xb, _ = predict_features(stack, rows=slice(r0, r1))
            X[lo:hi] = Xb[picked[lo:hi] - r0 * w]
    samples = np.bincount(y, minlength=n_classes + 1)[1:].astype(np.int64)
    say(f"Training cells: {y.size} of {cand.size} ({params.sampling} sampling); per class "
        f"{' '.join(str(int(v)) for v in samples)}")
    present = np.flatnonzero(samples) + 1
    if present.size < 2:
        raise ValueError(f"the training sample holds {present.size} class(es); the network needs "
                         "at least 2 (raise sample_rate or use uniform sampling)")
    for k in np.flatnonzero(samples == 0) + 1:
        warnings.warn(f"class {k} has no training cell; its probability is 0 everywhere",
                      RuntimeWarning, stacklevel=2)

    net = MLPClassifier(hidden_layer_sizes=(params.hidden,), activation="tanh", solver="lbfgs",
                        alpha=params.decay, max_iter=params.max_iter, random_state=params.seed)
    model = make_pipeline(StandardScaler(), net)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    converged = not any(issubclass(c.category, ConvergenceWarning) for c in caught)
    if not converged:
        warnings.warn(f"the network did not converge in {params.max_iter} iterations",
                      RuntimeWarning, stacklevel=2)
    def probs(Xc: np.ndarray) -> np.ndarray:
        out = np.zeros((Xc.shape[0], n_classes))
        out[:, net.classes_ - 1] = model.predict_proba(Xc)
        return out

    P_train = probs(X)
    onehot = np.zeros_like(P_train)
    onehot[np.arange(y.size), y - 1] = 1.0
    accuracy = float((P_train.argmax(axis=1) + 1 == y).mean())
    rmse = float(np.sqrt(((P_train - onehot) ** 2).mean()))
    say(f"Network: {len(names)} inputs, {params.hidden} hidden, {n_classes} outputs; "
        f"{net.n_iter_} iterations{'' if converged else ' (not converged)'}; training accuracy "
        f"{accuracy:.4f}, RMSE {rmse:.6g}")
    bands = np.full((n_classes, h * w), HP_NODATA, np.float64)
    for r0, r1 in blocks:
        sel = np.flatnonzero(ok[r0 * w:r1 * w])
        if sel.size:
            Xb, _ = predict_features(stack, rows=slice(r0, r1))
            bands[:, r0 * w + sel] = probs(Xb[sel]).T
    paths = [write_raster(out_dir / potential_name(k, class_names), bands[k - 1].reshape(h, w),
                          grid, "float64", HP_NODATA)
             for k in range(1, n_classes + 1)]
    return ANNResult(paths, samples, accuracy, rmse, int(net.n_iter_), converged, names, lines)
