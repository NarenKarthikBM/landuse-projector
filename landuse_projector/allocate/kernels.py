"""Numerical kernels of the cellular allocation."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit


class KernelConfig(NamedTuple):
    n: int                 # neighbourhood window size (odd)
    theta: float           # current threshold base
    mu: float              # expansion coefficient
    seed_cap: float        # seeds allowed this stage
    iteration: int         # global iteration index (not reset per stage)
    free_after: int        # iterations under the surplus-to-short rule
    dev_type: int          # planning-zone class (0 = none)
    dev_weight: float
    lulc_min: int
    lulc_max: int
    lulc_nodata: int
    has_policy: bool
    policy_nodata: int     # -1 when the constraint has no nodata
    uniform15: bool
    normal_sd: float
    ring8: bool            # peak test on the 3x3 ring
    rng_seed: int
    trade: bool = False    # a class at its target may give a cell to a class below its own


# SplitMix64 generator, state in a uint64 array of length 1.
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S11 = np.uint64(11)
_S27 = np.uint64(27)
_S30 = np.uint64(30)
_S31 = np.uint64(31)
_S49 = np.uint64(49)
_INV53 = 1.0 / 9007199254740992.0


@njit(cache=True)
def _next(state):
    state[0] += _GOLDEN
    z = state[0]
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True)
def _uniform(state, u15):
    if u15:
        return float(_next(state) >> _S49) / 32767.0
    return float(_next(state) >> _S11) * _INV53


@njit(cache=True)
def _normal(state):
    u1 = (float(_next(state) >> _S11) + 1.0) * _INV53
    u2 = float(_next(state) >> _S11) * _INV53
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@njit(cache=True)
def _permutation(m, state):
    order = np.arange(m)
    for i in range(m - 1, 0, -1):
        j = np.int64(_next(state) % np.uint64(i + 1))
        t = order[i]
        order[i] = order[j]
        order[j] = t
    return order


@njit(cache=True)
def neighbour_counts(cur, r, c, n, n_classes, out):
    """Fill out[k] with class k+1 cells in the window, centre excluded."""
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
def peak_flag(P, r, c, n, ring8):
    """Peak test; returns bool."""
    h, w = P.shape
    m = 3 if ring8 else n
    half = m // 2
    v = P[r, c]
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
        if not v > P[rr, cc]:
            return False
        seen += 1
        if seen == 8:
            break
    return True


@njit(cache=True)
def count_blocked(counts, demand, a, ch, trade):
    """True when the class counts forbid a -> ch: ch has reached its target, or a has.

    With ``trade``, a class at or below its target may still give a cell, but only to a class
    below its own target: it can pass cells on and be refilled, but cannot leak to a class that
    already has enough. A class above its target gives as usual.
    """
    if counts[ch - 1] == demand[ch - 1]:
        return True
    if trade:
        return counts[a - 1] <= demand[a - 1] and counts[ch - 1] > demand[ch - 1]
    return counts[a - 1] == demand[a - 1]


@njit(cache=True)
def roulette(op, u):
    """1 + chosen index, or 0 to keep."""
    s = 0.0
    for k in range(op.shape[0]):
        s += op[k]
    if s == 0.0 or math.isnan(s) or u >= 1.0:
        return 0
    run = 0.0
    for k in range(op.shape[0]):
        run += op[k] / s
        if run > u:
            return k + 1
    return 0


@njit(cache=True)
def cars_iteration(cur, nxt, P, prob_nodata, policy, counts, demand, gap0, D, w, TM,
                   seeds_used, tally, cfg):
    """One allocation iteration; writes nxt."""
    h, w_ = cur.shape
    n_cls = P.shape[0]
    n = cfg.n
    denom = float(n * n - 1)
    state = np.empty(1, np.uint64)
    state[0] = np.uint64(cfg.rng_seed)
    u15 = cfg.uniform15
    z = cfg.dev_type
    zone_on = z > 0 and z <= n_cls and cfg.has_policy
    cnt = np.zeros(n_cls, np.int64)
    op = np.zeros(n_cls)
    order = _permutation(h * w_, state)
    for idx in order:
        r = idx // w_
        c = idx % w_
        a = np.int64(cur[r, c])
        if a < cfg.lulc_min or a > cfg.lulc_max:
            nxt[r, c] = cfg.lulc_nodata
            continue
        nxt[r, c] = a
        if prob_nodata[r, c]:
            continue
        neighbour_counts(cur, r, c, n, n_cls, cnt)
        for k in range(n_cls):
            pk = P[k, r, c]
            omega = w[k] * cnt[k] / denom
            if (cnt[k] == 0 and k + 1 != a and seeds_used[0] < cfg.seed_cap
                    and pk > cfg.theta and peak_flag(P[k], r, c, n, cfg.ring8)):
                u1 = _uniform(state, u15)
                if u1 < pk:
                    omega = w[k] * u1 * pk * cfg.mu
                    seeds_used[0] += 1
            op[k] = omega * pk * D[k]
        zone_cell = zone_on and policy[r, c] == 2
        if zone_cell and z != a:
            k = z - 1
            if cnt[k] == 0:
                op[k] = _uniform(state, u15) * P[k, r, c] * D[k] * cfg.dev_weight
            else:
                op[k] = w[k] * cnt[k] / denom * P[k, r, c] * D[k] * cfg.dev_weight
        ch = roulette(op, _uniform(state, u15))
        if ch == 0 or ch == a or TM[a - 1, ch - 1] == 0:
            continue
        if ch < cfg.lulc_min or ch > cfg.lulc_max:
            continue
        if count_blocked(counts, demand, a, ch, cfg.trade):
            continue
        if not (zone_cell and ch == z):
            pc = P[ch - 1, r, c]
            rr = 1.0 + cfg.normal_sd * _normal(state)
            if not (pc > cfg.theta * rr and pc > _uniform(state, u15)):
                continue
        if cfg.has_policy:
            pv = np.int64(policy[r, c])
            if pv == 0 or pv == cfg.policy_nodata:
                continue
        if cfg.iteration < cfg.free_after and not (gap0[a - 1] < 0 and gap0[ch - 1] > 0):
            continue
        nxt[r, c] = ch
        counts[ch - 1] += 1
        counts[a - 1] -= 1
        tally[a - 1, ch - 1] += 1
