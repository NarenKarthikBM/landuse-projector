"""Cellular allocation by self-adaptive inertia and roulette competition.

Each iteration, every convertible cell spins a roulette over all classes. Class k's sector is its
combined probability

    TP_k = P_k x Omega_k x Inertia_k x ease(c -> k),

where c is the cell's current class and:

- ``P_k`` is the class's probability of occurrence (the potential band, in [0, 1]);
- ``Omega_k`` is its neighbourhood density: the share of class-k cells among the N x N - 1
  neighbours (from the map at the end of the previous iteration) times the weight ``w_k``;
- ``Inertia_k`` applies to the current class only (1 for every other class). It starts at 1 and
  adapts after each iteration: if class k's gap to its demand widened in the wrong direction, the
  inertia grows (class below demand) or shrinks (class above demand) by the ratio of the last two
  gaps, otherwise it is kept;
- ``ease(c -> k) = transition_matrix[c][k] x (1 - conversion_cost[c][k])``.

The class whose sector the random number falls in occupies the cell. Demand is held by one guard:
a class that has reached its demand (or was given none to reach) neither gains nor loses cells, so
no class passes its target. ``guard`` adds to that: ``start`` also keeps every class within its
stage-start distance from demand (a class that must grow never falls below its start count, one
that must shrink never rises above it); ``direction`` lets a class gain only while below demand and
lose only while above it. ``reached`` (the default) adds nothing: cells compete freely.
Cells are visited in a random row order per iteration and the class
counts are updated as cells change. The stage stops when every class meets its demand or at
``max_iterations``.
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
from numba import njit

from landuse_projector.allocate.cars import (
    CARSResult,
    IterationState,
    StageResult,
    StopReason,
    _load_potentials,
    _seed_for,
)
from landuse_projector.allocate.kernels import _next, _uniform, neighbour_counts
from landuse_projector.io.raster import exact_minmax, raster_info, read_raster, write_raster
from landuse_projector.outputs import PROGRESS_LOGGER, simulated_name
from landuse_projector.prep.convert import low_byte

__all__ = ["InertiaParams", "run_inertia_ca", "update_inertia"]


_GUARDS = {"reached": 0, "start": 1, "direction": 2}


@dataclass(kw_only=True)
class InertiaParams:
    neighborhood: int = 3
    neighborhood_weights: list[float]
    transition_matrix: list[list[float]]
    conversion_cost: list[list[float]] | None = None
    demand: list[list[int]]
    max_iterations: int = 1000
    guard: Literal["reached", "start", "direction"] = "reached"
    seed: int = 0
    _ease: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        n = int(self.neighborhood)
        if n < 3 or n % 2 == 0:
            raise ValueError(f"neighborhood must be an odd size of 3 or more, got {n}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be at least 1, got {self.max_iterations}")
        if self.guard not in _GUARDS:
            raise ValueError(f"unknown guard {self.guard!r}; expected one of {sorted(_GUARDS)}")
        tm = np.asarray(self.transition_matrix, np.float64)
        if tm.ndim != 2 or tm.shape[0] != tm.shape[1]:
            raise ValueError("the transition matrix must be N x N")
        cost = (np.zeros_like(tm) if self.conversion_cost is None
                else np.asarray(self.conversion_cost, np.float64))
        if cost.shape != tm.shape:
            raise ValueError(f"conversion_cost must be {tm.shape[0]} x {tm.shape[0]}")
        if ((cost < 0) | (cost > 1)).any():
            raise ValueError("conversion_cost entries must be in [0, 1]")
        self._ease = tm * (1.0 - cost)


def update_inertia(inertia: np.ndarray, gap_prev: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """Inertia after an iteration, from the gaps (demand - count) before (``gap_prev``) and after
    (``gap``) it. Kept when the gap did not widen; below demand and widening, times gap/gap_prev;
    above demand and widening, times gap_prev/gap."""
    out = inertia.astype(np.float64).copy()
    d2, d1 = gap_prev.astype(np.float64), gap.astype(np.float64)
    up = (0 < d2) & (d2 < d1)
    down = (d1 < d2) & (d2 < 0)
    out[up] *= d1[up] / d2[up]
    out[down] *= d2[down] / d1[down]
    return out


@njit(cache=True)
def inertia_iteration(cur, nxt, P, prob_nodata, policy, counts, demand, gap0, inertia, w, ease,
                      tally, n, lulc_nodata, has_policy, policy_nodata, guard, rng_seed):
    """One sweep: roulette over TP for every convertible cell; ``counts`` and ``tally`` updated.
    ``guard`` (besides freezing a class at its demand): 1 = refuse a change that takes either class
    further from its demand than at the stage start; 2 = refuse one that takes either class further
    from its demand at all."""
    h, wd = cur.shape
    k_n = counts.shape[0]
    m = n * n - 1
    state = np.empty(1, np.uint64)
    state[0] = np.uint64(rng_seed)
    order = np.arange(h)
    for i in range(h - 1, 0, -1):
        j = np.int64(_next(state) % np.uint64(i + 1))
        t = order[i]
        order[i] = order[j]
        order[j] = t
    nb = np.zeros(k_n, np.int64)
    tp = np.zeros(k_n, np.float64)
    for oi in range(h):
        r = order[oi]
        for c in range(wd):
            v = np.int64(cur[r, c])
            nxt[r, c] = cur[r, c]
            if v < 1 or v > k_n or v == lulc_nodata or prob_nodata[r, c]:
                continue
            if has_policy:
                pv = np.int64(policy[r, c])
                if pv == 0 or pv == policy_nodata:
                    continue
            ci = v - 1
            if gap0[ci] * (demand[ci] - counts[ci]) <= 0:
                continue                      # the current class is at its demand
            neighbour_counts(cur, r, c, n, k_n, nb)
            total = 0.0
            for k in range(k_n):
                x = P[k, r, c] * (nb[k] / m) * w[k] * ease[ci, k]
                if k == ci:
                    x *= inertia[ci]
                if not (x > 0.0):
                    x = 0.0
                tp[k] = x
                total += x
            if total <= 0.0:
                continue
            u = _uniform(state, False) * total
            pick = k_n - 1
            acc = 0.0
            for k in range(k_n):
                acc += tp[k]
                if u < acc:
                    pick = k
                    break
            if pick == ci or tp[pick] <= 0.0:
                continue
            if gap0[pick] * (demand[pick] - counts[pick]) <= 0:
                continue                      # the target class is at its demand
            if guard == 1 and ((gap0[pick] < 0 and demand[pick] - counts[pick] - 1 < gap0[pick])
                               or (gap0[ci] > 0 and demand[ci] - counts[ci] + 1 > gap0[ci])):
                continue                      # a class would drift past its stage-start gap
            if guard == 2 and (gap0[pick] < 0 or gap0[ci] > 0):
                continue                      # a class would move away from its demand
            nxt[r, c] = pick + 1
            counts[pick] += 1
            counts[ci] -= 1
            tally[ci, pick] += 1


@dataclass
class InertiaRunResult(CARSResult):
    inertia: list[list[float]] = field(default_factory=list)   # final inertia per stage


def run_inertia_ca(start_path, potential_paths, out_dir, params: InertiaParams,
                   constraint_path=None, log: Callable[[str], None] | None = None,
                   on_iteration: Callable[[IterationState], None] | None = None) -> InertiaRunResult:
    """Run every demand row as one stage; writes ``out_dir/simulated_<stage>.tif`` only.

    ``potential_paths`` holds one probability band per class (uint8 1..255 or float64 in [0, 1],
    as CARS reads them). ``constraint_path``: 0 = frozen, any other value = convertible, its nodata
    = frozen.
    """
    lines: list[str] = []
    progress = logging.getLogger(PROGRESS_LOGGER)

    def say(msg: str) -> None:
        lines.append(msg)
        progress.info(msg)
        if log is not None:
            log(msg)

    out_dir = Path(out_dir)
    start = read_raster(start_path)
    grid, nd = start.grid, start.nodata
    if start.dtype != "uint8":
        raise ValueError(f"{start_path}: the start map must be uint8, got {start.dtype}")
    valid_nd = None if nd is None or not math.isfinite(nd) else int(low_byte(np.asarray(nd)))
    lo, hi = exact_minmax(start.data, valid_nd)
    if int(lo) < 1:
        raise ValueError(f"{start_path}: class 0 is not allowed (exact min {int(lo)})")
    p = params
    n = len(p.neighborhood_weights)
    if int(hi) > n:
        raise ValueError(f"{start_path}: class {int(hi)} found, but only {n} classes are configured")
    if p._ease.shape != (n, n):
        raise ValueError(f"the transition matrix must be {n} x {n}")
    if len(p.demand) < 1 or any(len(r) != n for r in p.demand):
        raise ValueError(f"need at least one demand row of {n} counts")
    lulc_nodata = 255 if valid_nd is None else valid_nd
    P, prob_nodata, pair = _load_potentials(potential_paths, n, grid, True)
    if pair:
        raise ValueError("the inertia allocator takes one probability band per class, not a pair "
                         "stack (potential.per_transition)")
    policy = np.ones((1, 1), np.uint8)
    policy_nodata = -1
    if constraint_path is not None:
        ci = raster_info(constraint_path)
        if ci.dtype != "uint8" or not ci.grid.same_as(grid):
            raise ValueError(f"{constraint_path}: the constraint must be uint8 on the start grid")
        policy = read_raster(constraint_path).data
        if ci.nodata is not None and math.isfinite(ci.nodata) and 0 <= ci.nodata <= 255:
            policy_nodata = int(ci.nodata)

    cur = start.data.copy()
    nxt = np.empty_like(cur)
    w = np.asarray(p.neighborhood_weights, np.float64)
    ease = np.ascontiguousarray(p._ease)

    def count(a: np.ndarray) -> np.ndarray:
        return np.bincount(a.ravel(), minlength=256)[1:n + 1].astype(np.int64)

    gi = 0
    stages: list[StageResult] = []
    final_inertia: list[list[float]] = []
    for y, row in enumerate(p.demand):
        label = y + 1
        demand = np.asarray(row, np.int64)
        counts = count(cur)
        start_counts = counts.copy()
        gap0 = demand - counts
        inertia = np.ones(n)
        gap_prev = gap0.copy()
        tally = np.zeros((n, n), np.int64)
        it = 0
        reason: StopReason
        say(f"Stage {label}: demand {' '.join(str(int(v)) for v in demand)}")
        while True:
            gap = demand - counts
            if it >= 1:
                inertia = update_inertia(inertia, gap_prev, gap)
            dev = int(np.abs(gap).sum())
            if dev == 0:
                reason = "deviation_zero"
                break
            if it >= p.max_iterations:
                reason = "max_iterations"
                warnings.warn(f"stage {label} stopped at max_iterations ({p.max_iterations}) "
                              f"with {dev} cells from its demand", RuntimeWarning, stacklevel=2)
                break
            gap_prev = gap
            inertia_iteration(cur, nxt, P, prob_nodata, policy, counts, demand, gap0, inertia, w,
                              ease, tally, int(p.neighborhood), lulc_nodata,
                              constraint_path is not None, policy_nodata, _GUARDS[p.guard],
                              _seed_for(p.seed, gi))
            cur, nxt = nxt, cur
            gi += 1
            it += 1
            say(f"Iteration {it}: counts {' '.join(str(int(v)) for v in counts)} / inertia "
                f"{' '.join(format(float(v), '.6g') for v in inertia)}")
            if on_iteration is not None:
                view = cur.view()
                view.flags.writeable = False
                on_iteration(IterationState(
                    stage=label, iteration=it, counts=[int(v) for v in counts],
                    demand=[int(v) for v in demand],
                    deviation=int(np.abs(demand - counts).sum()), map=view))
        out = cur.copy()
        out[(out < 1) | (out > n)] = lulc_nodata
        path = write_raster(out_dir / simulated_name(label), out, grid, "uint8", lulc_nodata)
        full = tally.copy()
        for i in range(n):
            full[i, i] = max(0, int(start_counts[i]) - int(tally[i].sum() - tally[i, i]))
        stages.append(StageResult(label=label, path=Path(path), iterations=it, stop_reason=reason,
                                  counts=[int(v) for v in counts], demand=[int(v) for v in demand],
                                  tally=full))
        final_inertia.append([float(v) for v in inertia])
    return InertiaRunResult(stages=stages, log=lines, inertia=final_inertia)
