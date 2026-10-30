"""Multi-resolution FoM and agreement.

Cells are grouped in ``factor x factor`` blocks (edge blocks are partial).
Inside a block a simulated change counts as a hit when the truth changed to
the same class anywhere in the block, so near misses stop being penalised as
the block grows.  At ``factor == 1`` the result equals :func:`fom_arrays` and
census overall accuracy exactly.
"""
from __future__ import annotations

import numpy as np

from landuse_projector.evaluate.fom import FomResult


def _prep(factor: int, *maps):
    if factor < 1:
        raise ValueError("factor must be >= 1")
    arrs = [np.asarray(m).astype(np.int64, copy=False) for m in maps]
    if any(a.ndim != 2 or a.shape != arrs[0].shape for a in arrs):
        raise ValueError("maps must be 2-D and have the same shape")
    return arrs


def _block_ids(shape, factor: int) -> np.ndarray:
    """Block index of every cell; partial edge blocks get their own ids."""
    rows, cols = shape
    nbc = -(-cols // factor)
    br = np.arange(rows) // factor
    bc = np.arange(cols) // factor
    return (br[:, None] * nbc + bc[None, :]).ravel()


def _counts(block: np.ndarray, code: np.ndarray, nblocks: int, ncodes: int) -> np.ndarray:
    flat = np.bincount(block * ncodes + code, minlength=nblocks * ncodes)
    return flat.reshape(nblocks, ncodes)


def multires_fom(initial, truth, sim, n: int, factor: int,
                 nodata: float | None) -> FomResult:
    i, t, s = _prep(factor, initial, truth, sim)
    block = _block_ids(i.shape, factor)
    i, t, s = i.ravel(), t.ravel(), s.ravel()
    ok = (i >= 1) & (i <= n)
    if nodata is not None:
        nd = int(nodata) & 0xFF
        ok &= (i != nd) & (t != nd) & (s != nd)
    i, t, s, block = i[ok], t[ok], s[ok], block[ok]
    if i.size == 0:
        hits = both = sum_t = sum_s = 0
    else:
        lo = int(min(t.min(), s.min(), 0))
        ncodes = int(max(t.max(), s.max())) - lo + 1
        nblocks = int(block.max()) + 1
        ct = t != i
        cs = s != i
        tk = _counts(block[ct], t[ct] - lo, nblocks, ncodes)
        sk = _counts(block[cs], s[cs] - lo, nblocks, ncodes)
        hits = int(np.minimum(tk, sk).sum())
        tb, sb = tk.sum(axis=1), sk.sum(axis=1)
        both = int(np.minimum(tb, sb).sum())
        sum_t, sum_s = int(tb.sum()), int(sb.sum())
    a, b, c, d = sum_t - both, hits, both - hits, sum_s - both
    with np.errstate(divide="ignore", invalid="ignore"):
        fb = np.float64(b)
        f = fb / np.float64(a + b + c + d)
        pa = fb / np.float64(a + b + c)
        ua = fb / np.float64(b + c + d)
    return FomResult(a, b, c, d, float(f), float(pa), float(ua))


def multires_agreement(sim, truth, n: int, factor: int,
                       nodata: float | None) -> float:
    s, t = _prep(factor, sim, truth)
    block = _block_ids(s.shape, factor)
    s, t = s.ravel(), t.ravel()
    ok = (s >= 1) & (t >= 1) & (s <= n) & (t <= n)
    if nodata is not None:
        nd = int(nodata) & 0xFF
        ok &= (s != nd) & (t != nd)
    s, t, block = s[ok], t[ok], block[ok]
    if s.size == 0:
        return float("nan")
    nblocks = int(block.max()) + 1
    cs = _counts(block, s, nblocks, n + 1)
    ct = _counts(block, t, nblocks, n + 1)
    return float(np.minimum(cs, ct).sum() / s.size)
