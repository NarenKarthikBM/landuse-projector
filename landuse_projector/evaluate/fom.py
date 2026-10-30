"""Figure of Merit: A/B/C/D counts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landuse_projector.io.raster import exact_minmax, read_raster


@dataclass
class FomResult:
    a: int
    b: int
    c: int
    d: int
    fom: float
    producers: float
    users: float


def fom_arrays(initial, truth, sim, nodata_initial: float | None, n: int) -> FomResult:
    i = np.asarray(initial).astype(np.int64, copy=False).ravel()
    t = np.asarray(truth).astype(np.int64, copy=False).ravel()
    s = np.asarray(sim).astype(np.int64, copy=False).ravel()
    if not (i.shape == t.shape == s.shape):
        raise ValueError("initial, truth and simulation must have the same shape")
    ok = (i >= 1) & (i <= n) & ~((i == t) & (t == s))
    if nodata_initial is not None:
        nd = int(nodata_initial) & 0xFF
        ok &= (i != nd) & (t != nd) & (s != nd)
    i, t, s = i[ok], t[ok], s[ok]
    a = int(np.count_nonzero((i == s) & (t != i)))
    b = int(np.count_nonzero((t == s) & (t != i)))
    c = int(np.count_nonzero((t != s) & (t != i) & (s != i)))
    d = int(np.count_nonzero((t == i) & (s != i)))
    with np.errstate(divide="ignore", invalid="ignore"):
        fb = np.float64(b)
        f = fb / np.float64(a + b + c + d)
        pa = fb / np.float64(a + b + c)
        ua = fb / np.float64(b + c + d)
    return FomResult(a, b, c, d, float(f), float(pa), float(ua))


def fom(initial_path, truth_path, sim_path) -> FomResult:
    ini = read_raster(initial_path)
    truth = read_raster(truth_path)
    sim = read_raster(sim_path)
    for name, r in ((initial_path, ini), (truth_path, truth), (sim_path, sim)):
        if r.dtype != "uint8":
            raise ValueError(f"{name}: FoM accepts Byte (uint8) maps only, got {r.dtype}")
    n = int(exact_minmax(sim.data, sim.nodata)[1])
    return fom_arrays(ini.data, truth.data, sim.data, ini.nodata, n)
