"""Scorecard, Kappa and transitions of rasters read row strip by row strip.

Each function returns exactly what its in-memory counterpart returns on the full arrays: counts
are summed over strips, multi-resolution blocks never straddle a strip (strips are a multiple of
every block factor tall), sampled Kappa draws its stream in the same row-major order, and landscape
patches are joined across strip boundaries with a union-find (8-connectivity).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
from numba import njit
from scipy import ndimage

from landuse_projector.evaluate.fom import ChangeCounts, FomResult, change_counts, change_metrics
from landuse_projector.evaluate.kappa import KappaResult, kappa_from_matrix
from landuse_projector.evaluate.multires import _block_ids, _counts
from landuse_projector.io.raster import is_nodata, read_rows, row_strips, strip_rows
from landuse_projector.rng import UniformStream

__all__ = ["kappa_files", "score_run_files", "transition_counts_files"]


def _strips(paths: Sequence[str | Path], multiple: int = 1):
    """Yield ``(r0, [strip of each raster])`` over rasters on one grid."""
    dss = [rasterio.open(p) for p in paths]
    try:
        h, w = dss[0].height, dss[0].width
        for ds, p in zip(dss[1:], paths[1:], strict=True):
            if (ds.height, ds.width) != (h, w):
                raise ValueError(f"{p} does not have the shape of {paths[0]}")
        for r0, r1 in row_strips(h, strip_rows(w, multiple=multiple)):
            yield r0, [read_rows(ds, r0, r1) for ds in dss]
    finally:
        for ds in dss:
            ds.close()


def transition_counts_files(start_path, end_path, n: int) -> np.ndarray:
    """:func:`~landuse_projector.evaluate.transitions.transition_counts` of two rasters."""
    m = np.zeros((n, n), dtype=np.int64)
    for _, (a, b) in _strips([start_path, end_path]):
        s = a.astype(np.int64).ravel()
        e = b.astype(np.int64).ravel()
        ok = (s >= 1) & (s <= n) & (e >= 1) & (e <= n)
        np.add.at(m, (s[ok] - 1, e[ok] - 1), 1)
    return m


def _kappa_cells(s, t, nodata, n):
    s = s.astype(np.int64, copy=False).ravel()
    t = t.astype(np.int64, copy=False).ravel()
    ok = (s >= 1) & (t >= 1) & (s <= n) & (t <= n)
    if nodata is not None:
        nd = int(nodata) & 0xFF
        ok &= (s != nd) & (t != nd)
    return s[ok], t[ok]


def kappa_files(sim_path, truth_path, nodata_sim: float | None, n: int,
                sampling: Literal["census", "sampled"] = "census", rate: float = 1.0,
                stream: UniformStream | None = None) -> KappaResult:
    """:func:`~landuse_projector.evaluate.kappa.kappa_arrays` of two rasters."""
    if sampling == "sampled" and stream is None:
        raise ValueError("sampling='sampled' needs a stream")
    if sampling not in ("census", "sampled"):
        raise ValueError(f"unknown sampling {sampling!r}")
    m = np.zeros((n, n), dtype=np.int64)
    for _, (a, b) in _strips([sim_path, truth_path]):
        s, t = _kappa_cells(a, b, nodata_sim, n)
        if sampling == "sampled":
            keep = stream.uniform(s.size) < rate
            s, t = s[keep], t[keep]
        np.add.at(m, (s - 1, t - 1), 1)
    return kappa_from_matrix(m)


def _fom_result(a: int, b: int, c: int, d: int) -> FomResult:
    with np.errstate(divide="ignore", invalid="ignore"):
        fb = np.float64(b)
        f = fb / np.float64(a + b + c + d)
        pa = fb / np.float64(a + b + c)
        ua = fb / np.float64(b + c + d)
    return FomResult(a, b, c, d, float(f), float(pa), float(ua))


class _MultiresFom:
    def __init__(self, factor: int):
        self.factor = factor
        self.hits = self.both = self.sum_t = self.sum_s = 0

    def add(self, i, t, s, n, nodata):
        block = _block_ids(i.shape, self.factor)
        i, t, s = i.ravel(), t.ravel(), s.ravel()
        ok = (i >= 1) & (i <= n)
        if nodata is not None:
            nd = int(nodata) & 0xFF
            ok &= (i != nd) & (t != nd) & (s != nd)
        i, t, s, block = i[ok], t[ok], s[ok], block[ok]
        if i.size == 0:
            return
        lo = int(min(t.min(), s.min(), 0))
        ncodes = int(max(t.max(), s.max())) - lo + 1
        nblocks = int(block.max()) + 1
        ct = t != i
        cs = s != i
        tk = _counts(block[ct], t[ct] - lo, nblocks, ncodes)
        sk = _counts(block[cs], s[cs] - lo, nblocks, ncodes)
        self.hits += int(np.minimum(tk, sk).sum())
        tb, sb = tk.sum(axis=1), sk.sum(axis=1)
        self.both += int(np.minimum(tb, sb).sum())
        self.sum_t += int(tb.sum())
        self.sum_s += int(sb.sum())

    def result(self) -> FomResult:
        a, b = self.sum_t - self.both, self.hits
        c, d = self.both - self.hits, self.sum_s - self.both
        return _fom_result(a, b, c, d)


class _MultiresAgree:
    def __init__(self, factor: int):
        self.factor = factor
        self.agree = 0
        self.total = 0

    def add(self, s, t, n, nodata):
        block = _block_ids(s.shape, self.factor)
        s, t = s.ravel(), t.ravel()
        ok = (s >= 1) & (t >= 1) & (s <= n) & (t <= n)
        if nodata is not None:
            nd = int(nodata) & 0xFF
            ok &= (s != nd) & (t != nd)
        s, t, block = s[ok], t[ok], block[ok]
        if s.size == 0:
            return
        nblocks = int(block.max()) + 1
        cs = _counts(block, s, nblocks, n + 1)
        ct = _counts(block, t, nblocks, n + 1)
        self.agree += int(np.minimum(cs, ct).sum())
        self.total += int(s.size)

    def result(self) -> float:
        if self.total == 0:
            return float("nan")
        return float(np.int64(self.agree) / self.total)


@njit(cache=True)
def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(cache=True)
def _union_pairs(parent, a, b):
    for k in range(a.size):
        ra = _find(parent, a[k])
        rb = _find(parent, b[k])
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb


@njit(cache=True)
def _roots(parent):
    for x in range(parent.size):
        parent[x] = _find(parent, x)


class _Patches:
    """Patches of one class across strips: labels, sizes, a union-find and edge counts."""

    def __init__(self):
        self.parent = np.zeros(1024, np.int64)  # label 0 = background; capacity doubles
        self.size = np.zeros(1024, np.int64)
        self.used = 1
        self.prev_mask: np.ndarray | None = None
        self.prev_labels: np.ndarray | None = None
        self.cells = 0
        self.edges = 0

    def add(self, mask: np.ndarray) -> None:
        struct = np.ones((3, 3), dtype=int)
        labelled, k = ndimage.label(mask, structure=struct)
        labelled = labelled.astype(np.int64)
        base = self.used - 1
        if k:
            sizes = np.bincount(labelled.ravel(), minlength=k + 1)[1:].astype(np.int64)
            need = self.used + k
            if need > self.parent.size:
                cap = max(need, 2 * self.parent.size)
                self.parent = np.concatenate([self.parent, np.zeros(cap - self.parent.size, np.int64)])
                self.size = np.concatenate([self.size, np.zeros(cap - self.size.size, np.int64)])
            self.parent[self.used:need] = np.arange(base + 1, base + k + 1)
            self.size[self.used:need] = sizes
            self.used = need
            labelled[labelled > 0] += base
        self.cells += int(mask.sum())
        self.edges += int(np.count_nonzero(mask[:, 1:] != mask[:, :-1])
                          + np.count_nonzero(mask[1:, :] != mask[:-1, :]))
        if self.prev_mask is not None:
            self.edges += int(np.count_nonzero(self.prev_mask != mask[0]))
            up, down = self.prev_labels, labelled[0]
            w = down.size
            pa, pb = [], []
            for d in (-1, 0, 1):
                lo, hi = max(0, -d), w - max(0, d)
                a = down[lo:hi]
                b = up[lo + d:hi + d]
                both = (a > 0) & (b > 0)
                pa.append(a[both])
                pb.append(b[both])
            a = np.concatenate(pa)
            b = np.concatenate(pb)
            if a.size:
                pairs = np.unique(np.stack([a, b], axis=1), axis=0)
                _union_pairs(self.parent, pairs[:, 0].copy(), pairs[:, 1].copy())
        self.prev_mask = mask[-1].copy()
        self.prev_labels = labelled[-1].copy()

    def result(self) -> tuple[int, int]:
        """(patch count, cells in the largest patch)."""
        if self.used == 1:
            return 0, 0
        parent = self.parent[:self.used]
        _roots(parent)
        totals = np.zeros(self.used, np.int64)
        np.add.at(totals, parent[1:], self.size[1:self.used])
        n = int(np.count_nonzero(parent[1:] == np.arange(1, self.used)))
        return n, int(totals.max())


def score_run_files(initial_path, truth_path, sim_path, n: int, nodata: float | None,
                    cell_area: float, resolutions: Sequence[int] = (1, 3, 10)) -> dict[str, float]:
    """:func:`~landuse_projector.evaluate.scorecard.score_run` of three rasters, strip by strip."""
    res = list(dict.fromkeys(resolutions))
    multiple = math.lcm(*[r for r in res if r > 1]) if any(r > 1 for r in res) else 1
    a = b = c = d = 0
    cc = ChangeCounts(np.zeros(n, np.int64), np.zeros(n, np.int64), 0, 0, 0)
    mfom = {r: _MultiresFom(r) for r in res if r > 1}
    magree = {r: _MultiresAgree(r) for r in res if r > 1}
    km = np.zeros((n, n), dtype=np.int64)
    tm = np.zeros((n, n), dtype=np.int64)
    classes = list(range(1, n + 1))
    patches = {cl: _Patches() for cl in classes}
    valid_cells = 0
    for _, (ia, ta, sa) in _strips([initial_path, truth_path, sim_path], multiple):
        i = ia.astype(np.int64)
        t = ta.astype(np.int64)
        s = sa.astype(np.int64)
        # FoM at resolution 1.
        fi, ft, fs = i.ravel(), t.ravel(), s.ravel()
        ok = (fi >= 1) & (fi <= n) & ~((fi == ft) & (ft == fs))
        if nodata is not None:
            nd = int(nodata) & 0xFF
            ok &= (fi != nd) & (ft != nd) & (fs != nd)
        fi, ft, fs = fi[ok], ft[ok], fs[ok]
        a += int(np.count_nonzero((fi == fs) & (ft != fi)))
        b += int(np.count_nonzero((ft == fs) & (ft != fi)))
        c += int(np.count_nonzero((ft != fs) & (ft != fi) & (fs != fi)))
        d += int(np.count_nonzero((ft == fi) & (fs != fi)))
        cc = cc + change_counts(i, t, s, nodata, n)
        for r in mfom:
            mfom[r].add(i, t, s, n, nodata)
            magree[r].add(s, t, n, nodata)
        ks, kt = _kappa_cells(s, t, nodata, n)
        np.add.at(km, (ks - 1, kt - 1), 1)
        ts, te = i.ravel(), s.ravel()
        tok = (ts >= 1) & (ts <= n) & (te >= 1) & (te <= n)
        np.add.at(tm, (ts[tok] - 1, te[tok] - 1), 1)
        valid_cells += int(np.isin(sa, classes).sum())
        for cl in classes:
            patches[cl].add(sa == cl)
    m: dict[str, float] = {}
    f = _fom_result(a, b, c, d)
    m.update(fom=f.fom, fom_a=f.a, fom_b=f.b, fom_c=f.c, fom_d=f.d,
             producers=f.producers, users=f.users)
    m.update(change_metrics(cc))
    for r in res:
        m[f"fom_r{r}"] = f.fom if r == 1 else mfom[r].result().fom
    k = kappa_from_matrix(km)
    m.update(kappa=k.kappa, oa=k.oa)
    for r in res:
        m[f"agree_r{r}"] = k.oa if r == 1 else magree[r].result()
    for x in range(n):
        for y in range(n):
            m[f"transition_{x + 1}_{y + 1}"] = tm[x, y]
    total_area = valid_cells * cell_area
    side = float(np.sqrt(cell_area))
    for cl in classes:
        pc, largest = patches[cl].result()
        cells, edges = patches[cl].cells, patches[cl].edges
        metrics = {
            "patch_count": int(pc),
            "mean_patch_area": (cells * cell_area / pc) if pc else 0.0,
            "largest_patch_index": (largest * cell_area / total_area * 100.0) if total_area else 0.0,
            "edge_density": (edges * side / (total_area / 10000.0)) if total_area else 0.0,
        }
        for name, v in metrics.items():
            m[f"class{cl}_{name}"] = v
    return {key: float(v) for key, v in m.items()}


def class_codes(path) -> tuple[np.ndarray, float | None]:
    """Sorted codes of the non-nodata cells of a raster, and its nodata."""
    with rasterio.open(path) as ds:
        nodata = ds.nodata
        codes: set = set()
        for r0, r1 in row_strips(ds.height, strip_rows(ds.width)):
            a = read_rows(ds, r0, r1)
            codes.update(np.unique(a[~is_nodata(a, nodata)]).tolist())
    return np.array(sorted(codes)), nodata
