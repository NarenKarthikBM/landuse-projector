"""Figure of Merit: A/B/C/D counts, per-class FoM and change percentages."""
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


@dataclass
class ChangeCounts:
    """Integer counts behind :func:`change_metrics`; ``hits``/``union`` index class k at k - 1."""
    hits: np.ndarray
    union: np.ndarray
    observed: int
    simulated: int
    valid: int

    def __add__(self, other: ChangeCounts) -> ChangeCounts:
        return ChangeCounts(self.hits + other.hits, self.union + other.union,
                            self.observed + other.observed, self.simulated + other.simulated,
                            self.valid + other.valid)


def change_counts(initial, truth, sim, nodata_initial: float | None, n: int) -> ChangeCounts:
    """Gains into each class 1..``n`` (hits: both maps, union: either map) and cells changed.

    Valid cells are those :func:`fom_arrays` scores, persistent cells included.
    """
    i = np.asarray(initial).astype(np.int64, copy=False).ravel()
    t = np.asarray(truth).astype(np.int64, copy=False).ravel()
    s = np.asarray(sim).astype(np.int64, copy=False).ravel()
    if not (i.shape == t.shape == s.shape):
        raise ValueError("initial, truth and simulation must have the same shape")
    ok = (i >= 1) & (i <= n)
    if nodata_initial is not None:
        nd = int(nodata_initial) & 0xFF
        ok &= (i != nd) & (t != nd) & (s != nd)
    i, t, s = i[ok], t[ok], s[ok]
    ct, cs = t != i, s != i
    gt = ct & (t >= 1) & (t <= n)
    gs = cs & (s >= 1) & (s <= n)
    both = gt & gs & (t == s)

    def per_class(codes):
        return np.bincount(codes, minlength=n + 1)[1:n + 1].astype(np.int64)

    union = per_class(t[gt]) + per_class(s[gs]) - per_class(t[both])
    return ChangeCounts(per_class(t[both]), union, int(np.count_nonzero(ct)),
                        int(np.count_nonzero(cs)), int(i.size))


def change_metrics(c: ChangeCounts) -> dict[str, float]:
    """``fom_class<k>`` (hits / union, NaN without gains), then ``observed_change_pct`` and
    ``simulated_change_pct`` (100 x changed / valid cells, NaN without valid cells)."""
    m: dict[str, float] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, (h, u) in enumerate(zip(c.hits, c.union, strict=True), start=1):
            m[f"fom_class{k}"] = float(np.float64(h) / np.float64(u))
        v = np.float64(c.valid)
        m["observed_change_pct"] = float(100.0 * c.observed / v)
        m["simulated_change_pct"] = float(100.0 * c.simulated / v)
    return m


def _read_scored(initial_path, truth_path, sim_path):
    ini = read_raster(initial_path)
    truth = read_raster(truth_path)
    sim = read_raster(sim_path)
    for name, r in ((initial_path, ini), (truth_path, truth), (sim_path, sim)):
        if r.dtype != "uint8":
            raise ValueError(f"{name}: FoM accepts Byte (uint8) maps only, got {r.dtype}")
    n = int(exact_minmax(sim.data, sim.nodata)[1])
    return ini, truth, sim, n


def fom(initial_path, truth_path, sim_path) -> FomResult:
    ini, truth, sim, n = _read_scored(initial_path, truth_path, sim_path)
    return fom_arrays(ini.data, truth.data, sim.data, ini.nodata, n)


def change_stats(initial_path, truth_path, sim_path) -> dict[str, float]:
    """:func:`change_metrics` of three Byte rasters; classes are 1..the simulation's maximum."""
    ini, truth, sim, n = _read_scored(initial_path, truth_path, sim_path)
    return change_metrics(change_counts(ini.data, truth.data, sim.data, ini.nodata, n))
