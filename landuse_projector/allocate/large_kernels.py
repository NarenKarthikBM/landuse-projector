"""Kernels of the large-raster allocation: memory-mapped arrays visited tile by tile.

The cell rule is :func:`landuse_projector.allocate.kernels.cars_iteration`'s, on potentials kept in
their file type (``P`` is ``(R, N, H, W)``: ``R == 1`` for one band per class, ``R == N`` for a
pair stack whose row is the cell's current class; uint8 values read as ``(v - 1) / 254``).

``tiled_iteration`` (one thread) visits tiles in random order and shuffles the cells of each tile;
class counts, the seed cap and every check stay shared and exact. ``parallel_iteration`` runs
batches of tiles at once: each tile proposes the changes that pass every check but the demand
counters (with its own random stream and a share of the seed cap), then the batch's proposals are
accepted in a random order while the from and to classes are not at demand.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from landuse_projector.allocate.kernels import _next, _normal, _permutation, _uniform, count_blocked, roulette

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


@njit(cache=True)
def pval(P, cur, pair, byte, lmin, lmax, k, r, c):
    """Potential of class k+1 at (r, c), as the in-memory path's float64 array holds it."""
    row = 0
    if pair:
        a = np.int64(cur[r, c])
        row = a - 1 if lmin <= a <= lmax else 0
    v = P[row, k, r, c]
    if byte:
        return (np.float64(v) - 1.0) / 254.0
    return np.float64(v)


@njit(cache=True)
def _peak(P, cur, pair, byte, lmin, lmax, k, r, c, n, ring8):
    h, w = cur.shape
    m = 3 if ring8 else n
    half = m // 2
    v = pval(P, cur, pair, byte, lmin, lmax, k, r, c)
    seen = 0
    for t in range(m * m):
        dr = t // m - half
        dc = t % m - half
        if dr == 0 and dc == 0:
            continue
        rr = r + dr
        cc = c + dc
        if rr < 0 or rr >= h or cc < 0 or cc >= w:
            return False
        if not v > pval(P, cur, pair, byte, lmin, lmax, k, rr, cc):
            return False
        seen += 1
        if seen == 8:
            break
    return True


@njit(cache=True)
def _neighbours(cur, r, c, n, n_classes, out):
    h, w = cur.shape
    half = n // 2
    for k in range(n_classes):
        out[k] = 0
    for rr in range(r - half, r + half + 1):
        if rr < 0 or rr >= h:
            continue
        for cc in range(c - half, c + half + 1):
            if cc < 0 or cc >= w or (rr == r and cc == c):
                continue
            v = np.int64(cur[rr, cc])
            if 1 <= v <= n_classes:
                out[v - 1] += 1


@njit(cache=True)
def _cell(cur, nxt, P, pair, byte, prob_nodata, policy, counts, demand, gap0, D, w, TM,
          seeds, seed_cap, cfg, check_counts, state, cnt, op, r, c):
    """The rule for one cell; writes ``nxt[r, c]`` (its class, or nodata) and returns the new class
    (0 = no change). With ``check_counts`` False the demand counters are left to the caller."""
    n_cls = P.shape[1]
    n = cfg.n
    denom = float(n * n - 1)
    u15 = cfg.uniform15
    lmin, lmax = cfg.lulc_min, cfg.lulc_max
    z = cfg.dev_type
    zone_on = z > 0 and z <= n_cls and cfg.has_policy
    a = np.int64(cur[r, c])
    if a < lmin or a > lmax:
        nxt[r, c] = cfg.lulc_nodata
        return 0
    nxt[r, c] = a
    if prob_nodata[r, c]:
        return 0
    _neighbours(cur, r, c, n, n_cls, cnt)
    for k in range(n_cls):
        pk = pval(P, cur, pair, byte, lmin, lmax, k, r, c)
        omega = w[k] * cnt[k] / denom
        if (cnt[k] == 0 and k + 1 != a and seeds[0] < seed_cap
                and pk > cfg.theta and _peak(P, cur, pair, byte, lmin, lmax, k, r, c, n, cfg.ring8)):
            u1 = _uniform(state, u15)
            if u1 < pk:
                omega = w[k] * u1 * pk * cfg.mu
                seeds[0] += 1
        op[k] = omega * pk * D[k]
    zone_cell = zone_on and policy[r, c] == 2
    if zone_cell and z != a:
        k = z - 1
        pz = pval(P, cur, pair, byte, lmin, lmax, k, r, c)
        if cnt[k] == 0:
            op[k] = _uniform(state, u15) * pz * D[k] * cfg.dev_weight
        else:
            op[k] = w[k] * cnt[k] / denom * pz * D[k] * cfg.dev_weight
    ch = roulette(op, _uniform(state, u15))
    if ch == 0 or ch == a or TM[a - 1, ch - 1] == 0:
        return 0
    if ch < lmin or ch > lmax:
        return 0
    if check_counts and count_blocked(counts, demand, a, ch, cfg.trade):
        return 0
    if not (zone_cell and ch == z):
        pc = pval(P, cur, pair, byte, lmin, lmax, ch - 1, r, c)
        rr = 1.0 + cfg.normal_sd * _normal(state)
        if not (pc > cfg.theta * rr and pc > _uniform(state, u15)):
            return 0
    if cfg.has_policy:
        pv = np.int64(policy[r, c])
        if pv == 0 or pv == cfg.policy_nodata:
            return 0
    if cfg.iteration < cfg.free_after and not (gap0[a - 1] < 0 and gap0[ch - 1] > 0):
        return 0
    return ch


@njit(cache=True)
def _tile_box(t, tile, h, w):
    ntc = (w + tile - 1) // tile
    r0 = (t // ntc) * tile
    c0 = (t % ntc) * tile
    return r0, min(h, r0 + tile), c0, min(w, c0 + tile)


@njit(cache=True)
def tiled_iteration(cur, nxt, P, pair, byte, prob_nodata, policy, counts, demand, gap0, D, w, TM,
                    seeds_used, tally, cfg, tile):
    """One iteration on one thread: tiles in random order, cells shuffled inside each tile."""
    h, w_ = cur.shape
    n_cls = P.shape[1]
    state = np.empty(1, np.uint64)
    state[0] = np.uint64(cfg.rng_seed)
    cnt = np.zeros(n_cls, np.int64)
    op = np.zeros(n_cls)
    n_tiles = ((h + tile - 1) // tile) * ((w_ + tile - 1) // tile)
    for t in _permutation(n_tiles, state):
        r0, r1, c0, c1 = _tile_box(t, tile, h, w_)
        tw = c1 - c0
        for idx in _permutation((r1 - r0) * tw, state):
            r = r0 + idx // tw
            c = c0 + idx % tw
            ch = _cell(cur, nxt, P, pair, byte, prob_nodata, policy, counts, demand, gap0, D, w,
                       TM, seeds_used, cfg.seed_cap, cfg, True, state, cnt, op, r, c)
            if ch == 0:
                continue
            a = np.int64(cur[r, c])
            nxt[r, c] = ch
            counts[ch - 1] += 1
            counts[a - 1] -= 1
            tally[a - 1, ch - 1] += 1


@njit(cache=True)
def _tile_seed(rng_seed, t):
    s = np.empty(1, np.uint64)
    s[0] = np.uint64(rng_seed) ^ (np.uint64(t + 1) * _GOLDEN)
    _next(s)
    return s


@njit(parallel=True, cache=True)
def _propose_batch(cur, nxt, P, pair, byte, prob_nodata, policy, counts, demand, gap0, D, w, TM,
                   cfg, tile, tiles, quotas, seeds_out, cand_cell, cand_to, cand_n):
    h, w_ = cur.shape
    n_cls = P.shape[1]
    for i in prange(tiles.size):
        t = tiles[i]
        state = _tile_seed(cfg.rng_seed, t)
        cnt = np.zeros(n_cls, np.int64)
        op = np.zeros(n_cls)
        seeds = np.zeros(1, np.int64)
        r0, r1, c0, c1 = _tile_box(t, tile, h, w_)
        tw = c1 - c0
        k = 0
        for idx in _permutation((r1 - r0) * tw, state):
            r = r0 + idx // tw
            c = c0 + idx % tw
            ch = _cell(cur, nxt, P, pair, byte, prob_nodata, policy, counts, demand, gap0, D, w,
                       TM, seeds, quotas[i], cfg, False, state, cnt, op, r, c)
            if ch != 0:
                cand_cell[i, k] = r * w_ + c
                cand_to[i, k] = ch
                k += 1
        cand_n[i] = k
        seeds_out[i] = seeds[0]


@njit(cache=True)
def _accept(cur, nxt, counts, demand, tally, cand_cell, cand_to, cand_n, state, trade):
    h, w_ = cur.shape
    total = 0
    for i in range(cand_n.size):
        total += cand_n[i]
    if total == 0:
        return
    flat = np.empty(total, np.int64)
    to = np.empty(total, np.int64)
    k = 0
    for i in range(cand_n.size):
        for j in range(cand_n[i]):
            flat[k] = cand_cell[i, j]
            to[k] = cand_to[i, j]
            k += 1
    for q in _permutation(total, state):
        cell = flat[q]
        r = cell // w_
        c = cell % w_
        ch = to[q]
        a = np.int64(cur[r, c])
        if count_blocked(counts, demand, a, ch, trade):
            continue
        nxt[r, c] = ch
        counts[ch - 1] += 1
        counts[a - 1] -= 1
        tally[a - 1, ch - 1] += 1


@njit(cache=True)
def _quotas(remaining, cells, cells_left, state):
    """Integer seed quotas, ``remaining * cells / cells_left`` each in expectation."""
    out = np.zeros(cells.size, np.float64)
    if remaining <= 0.0 or cells_left <= 0:
        return out
    for i in range(cells.size):
        q = remaining * cells[i] / cells_left
        f = math.floor(q)
        if _uniform(state, False) < q - f:
            f += 1.0
        out[i] = f
    return out


@njit(cache=True)
def _cells(t, tile, h, w):
    r0, r1, c0, c1 = _tile_box(t, tile, h, w)
    return (r1 - r0) * (c1 - c0)


def parallel_iteration(cur, nxt, P, pair, byte, prob_nodata, policy, counts, demand, gap0, D, w,
                       TM, seeds_used, tally, cfg, tile, batch):
    """One iteration with batches of ``batch`` tiles in parallel (propose, then accept)."""
    h, w_ = cur.shape
    state = np.empty(1, np.uint64)
    state[0] = np.uint64(cfg.rng_seed)
    n_tiles = ((h + tile - 1) // tile) * ((w_ + tile - 1) // tile)
    order = _permutation(n_tiles, state)
    cells = np.array([_cells(int(t), tile, h, w_) for t in order], np.int64)
    left = int(cells.sum())
    size = tile * tile
    cand_cell = np.empty((batch, size), np.int64)
    cand_to = np.empty((batch, size), np.int64)
    cand_n = np.zeros(batch, np.int64)
    seeds_out = np.zeros(batch, np.int64)
    for b0 in range(0, n_tiles, batch):
        tiles = order[b0:b0 + batch]
        bc = cells[b0:b0 + batch]
        quotas = _quotas(float(cfg.seed_cap) - float(seeds_used[0]), bc.astype(np.float64),
                         left, state)
        m = tiles.size
        _propose_batch(cur, nxt, P, pair, byte, prob_nodata, policy, counts, demand, gap0, D, w,
                       TM, cfg, tile, tiles, quotas, seeds_out[:m], cand_cell[:m], cand_to[:m],
                       cand_n[:m])
        seeds_used[0] += int(seeds_out[:m].sum())
        _accept(cur, nxt, counts, demand, tally, cand_cell[:m], cand_to[:m], cand_n[:m], state,
                cfg.trade)
        left -= int(bc.sum())
