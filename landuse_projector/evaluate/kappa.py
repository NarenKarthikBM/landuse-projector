"""Kappa validation: confusion matrix and measures."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from landuse_projector.io.raster import exact_minmax, read_raster
from landuse_projector.rng import UniformStream


@dataclass
class KappaResult:
    matrix: np.ndarray       # matrix[s-1, t-1]: rows = simulation, columns = truth
    kappa: float
    oa: float
    commission: np.ndarray
    omission: np.ndarray
    producers: np.ndarray
    users: np.ndarray
    n_samples: int


def kappa_arrays(
    sim: np.ndarray,
    truth: np.ndarray,
    nodata_sim: float | None,
    n: int,
    sampling: Literal["census", "sampled"] = "census",
    rate: float = 1.0,
    stream: UniformStream | None = None,
) -> KappaResult:
    s = np.asarray(sim).astype(np.int64, copy=False).ravel()
    t = np.asarray(truth).astype(np.int64, copy=False).ravel()
    if s.shape != t.shape:
        raise ValueError("simulation and truth must have the same shape")
    ok = (s >= 1) & (t >= 1) & (s <= n) & (t <= n)   # <1 can never index the matrix
    if nodata_sim is not None:
        nd = int(nodata_sim) & 0xFF
        ok &= (s != nd) & (t != nd)
    s, t = s[ok], t[ok]            # row-major candidate order
    if sampling == "sampled":
        if stream is None:
            raise ValueError("sampling='sampled' needs a stream")
        keep = stream.uniform(s.size) < rate
        s, t = s[keep], t[keep]
    elif sampling != "census":
        raise ValueError(f"unknown sampling {sampling!r}")

    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (s - 1, t - 1), 1)
    return kappa_from_matrix(m)


def kappa_from_matrix(m: np.ndarray) -> KappaResult:
    """Kappa and the other measures of a confusion matrix (rows = simulation)."""
    row = m.sum(axis=1).astype(np.float64)
    col = m.sum(axis=0).astype(np.float64)
    diag = np.diagonal(m).astype(np.float64)
    total = float(m.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        prod = float(np.sum(row * col))
        kap = (total * diag.sum() - prod) / (total * total - prod)
        oa = diag.sum() / total
        commission = (row - diag) / row
        omission = (col - diag) / col
        producers = diag / col
        users = diag / row
    return KappaResult(m, float(kap), float(oa), commission, omission,
                       producers, users, int(total))


def kappa(sim_path, truth_path, sampling: Literal["census", "sampled"] = "census",
          rate: float = 1.0, stream: UniformStream | None = None) -> KappaResult:
    sim = read_raster(sim_path)
    truth = read_raster(truth_path)
    for name, r in ((sim_path, sim), (truth_path, truth)):
        if r.dtype != "uint8":
            raise ValueError(f"{name}: Kappa accepts Byte (uint8) maps only, got {r.dtype}")
    n = int(exact_minmax(truth.data, truth.nodata)[1])
    return kappa_arrays(sim.data, truth.data, sim.nodata, n, sampling, rate, stream)
