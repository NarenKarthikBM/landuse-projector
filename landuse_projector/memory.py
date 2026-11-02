"""Memory budget and per-stage plan: run each stage in memory when it fits, block by block when not.

:func:`plan_memory` reads raster headers only and estimates each stage's peak memory on its normal
(in-memory) path. A stage whose estimate exceeds the budget takes its large-raster path:

- ``expansion``: land expansion maps written row strip by row strip (same pixels);
- ``leas``: drivers and training maps read block by block (same outputs);
- ``cars``: maps and potentials memory-mapped in a scratch folder, tiles visited in random order
  (statistically equivalent; ``allocation.threads > 1`` runs tiles in parallel);
- ``evaluate``: scorecard summed over row strips (same numbers).

LEAS training (the sample matrix and the forests) is held on both paths: when it alone does not fit,
``potential.threads`` is lowered, and if it still does not fit at one thread the plan reports the
largest ``sample_rate`` that would. The estimates are deliberately rough upper bounds.
"""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from landuse_projector.io import raster as _raster

if TYPE_CHECKING:
    from landuse_projector.config import ExperimentConfig

__all__ = ["MemoryPlan", "StagePlan", "available_bytes", "budget_bytes", "plan_memory"]

GB = 1024 ** 3
BUDGET_SHARE = 0.8          # share of available RAM used when no budget is set
NODES_PER_ROW = 0.5         # tree nodes per training row of a fully grown tree (measured 0.15-0.36)
NODE_BYTES = 80             # scikit-learn node record plus its value array
TILE = 512                  # CARS tile side on the large path

Path_ = Literal["normal", "large"]


@dataclass
class StagePlan:
    stage: str
    path: Path_
    normal_bytes: int           # estimated peak on the normal path
    large_bytes: int            # estimated peak on the large path
    threads: int | None = None  # threads the stage will use (None: not threaded)
    scratch_bytes: int = 0      # scratch disk on the large path
    note: str = ""

    def line(self, budget: int) -> str:
        need = self.normal_bytes if self.path == "normal" else self.large_bytes
        s = (f"{self.stage}: {self.path} path (needs ~{_gb(need)}, normal path ~{_gb(self.normal_bytes)}, "
             f"budget {_gb(budget)})")
        if self.threads is not None:
            s += f", {self.threads} thread(s)"
        if self.scratch_bytes:
            s += f", scratch {_gb(self.scratch_bytes)}"
        if self.note:
            s += f"; {self.note}"
        return s


@dataclass
class MemoryPlan:
    budget: int
    mode: str
    stages: dict[str, StagePlan] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    scratch: Path | None = None

    def path(self, stage: str) -> Path_:
        sp = self.stages.get(stage)
        return sp.path if sp is not None else "normal"

    def large(self, stage: str) -> bool:
        return self.path(stage) == "large"

    def threads(self, stage: str, default: int) -> int:
        sp = self.stages.get(stage)
        return sp.threads if sp is not None and sp.threads is not None else default

    def lines(self) -> list[str]:
        return [sp.line(self.budget) for sp in self.stages.values()]

    def record(self) -> dict:
        return {"budget_bytes": self.budget, "mode": self.mode,
                "scratch": None if self.scratch is None else str(self.scratch),
                "stages": {k: asdict(v) for k, v in self.stages.items()}}


def _gb(b: float) -> str:
    return f"{b / GB:.1f} GB" if b >= 0.1 * GB else f"{b / 1024 ** 2:.0f} MB"


def available_bytes() -> int:
    """Available RAM: ``MemAvailable`` on Linux, else physical RAM."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 8 * GB


def budget_bytes(budget_gb: float | None) -> int:
    if budget_gb is not None:
        return int(budget_gb * GB)
    return int(available_bytes() * BUDGET_SHARE)


# ---------------------------------------------------------------- estimates

def _itemsize(dtype: str) -> int:
    import numpy as np
    return np.dtype(dtype).itemsize


def leas_training_bytes(samples: float, n_drivers: int, n_classes: int, n_trees: int,
                        threads: int, model: str = "forest") -> tuple[float, float]:
    """``(fixed, per_sample)`` bytes of LEAS training: peak = fixed + per_sample * samples.

    Samples and background features (float32), the feature temporaries, one class's training
    matrix and its float64 copies for the driver contributions, the tree builds in flight, the
    vote matrix, and every class's fitted model.
    """
    j = max(n_drivers, 1)
    sub = 0.66
    build = threads * sub * (4 * j + 24)                 # each thread copies its rows
    votes = n_trees * 18                                 # int64 votes, bool masks
    fit = 4 * j + build + votes + 16 * j                 # Xk, builds, votes, contribution copies
    peak_step = max(20 * j, fit)
    if model == "gbm":
        trees = n_classes * n_trees * 64                 # bounded leaves; histograms small
    else:
        trees = n_classes * n_trees * sub * NODES_PER_ROW * NODE_BYTES
    per = 8 * j + peak_step + trees
    return 64 * 1024 ** 2, per


def _cells(grid) -> int:
    return int(grid.width) * int(grid.height)


def plan_memory(cfg: ExperimentConfig, budget: int | None = None) -> MemoryPlan:
    """The per-stage plan for ``cfg`` from raster headers (see the module docstring)."""
    from landuse_projector.config import (
        ANNConfig,
        InertiaCAConfig,
        LEASConfig,
        PrecomputedPotentialConfig,
    )
    from landuse_projector.potential.drivers import list_drivers

    mem = cfg.memory
    budget = budget_bytes(mem.budget_gb) if budget is None else budget
    plan = MemoryPlan(budget=budget, mode=mem.mode)
    plan.scratch = Path(mem.scratch) if mem.scratch is not None else Path(cfg.output) / "scratch"
    try:
        start = _raster.raster_info(cfg.allocation.start)
    except Exception:       # preflight reports unreadable inputs
        return plan
    cells = _cells(start.grid)
    n = len(cfg.classes)
    strip = _raster.STRIP_CELLS

    def choose(stage: str, normal: float, large: float, **kw) -> StagePlan:
        if mem.mode == "normal":
            path: Path_ = "normal"
        elif mem.mode == "large":
            path = "large"
        else:
            path = "normal" if normal <= budget else "large"
        sp = StagePlan(stage, path, int(normal), int(large), **kw)
        plan.stages[stage] = sp
        return sp

    pot = cfg.potential
    lulc_mode = isinstance(pot, LEASConfig) and pot.input == "lulc"
    if not lulc_mode and not isinstance(pot, (PrecomputedPotentialConfig, ANNConfig)):
        maps = 2 if cfg.calibration.periods is None else 2 * len(cfg.calibration.periods)
        choose("expansion", cells * (maps * 2 + 6), strip * 12)

    if isinstance(pot, LEASConfig):
        try:
            nj = len(list_drivers(pot.drivers))
        except Exception:
            nj = 0
        nf = len(pot.future_drivers)
        band = 8 if pot.high_precision else 1
        samples = pot.sample_rate * cells
        model = "gbm" if getattr(pot, "method", "leas") == "gbm" else "forest"
        fixed, per = leas_training_bytes(samples, nj, n, pot.n_trees, pot.threads, model)
        try:
            block = max(_raster.raster_info(d).block_rows for d in list_drivers(pot.drivers))
        except Exception:
            block = 1
        width = start.grid.width
        strip_cells = max(strip, min(block, start.grid.height) * width)
        # Normal: the float64 stack, sampling temporaries and the bands. Large: one raw strip per
        # driver (cached), its float64 block, and the sampling temporaries of one strip.
        maps_normal = cells * (8 * nj + 8 * nf + 42 + n * band)
        maps_large = strip_cells * (8 * (nj + nf) + 42) + 2 * 1024 ** 2 * 8 * (nj + n)
        normal = maps_normal + fixed + per * samples
        large = maps_large + fixed + per * samples
        sp = choose("leas", normal, large, threads=pot.threads)
        train_budget = budget - (maps_large if sp.path == "large" else maps_normal)
        threads = pot.threads
        while threads > 1 and fixed + per * samples > train_budget:
            threads -= 1
            fixed, per = leas_training_bytes(samples, nj, n, pot.n_trees, threads, model)
        if threads != pot.threads:
            sp.threads = threads
            sp.note = f"potential.threads lowered from {pot.threads} to fit the training"
            sp.large_bytes = int(maps_large + fixed + per * samples)
        if train_budget <= fixed:
            plan.problems.append(
                f"memory: the budget {_gb(budget)} is too small even for LEAS's large-raster path "
                f"(~{_gb(maps_large + fixed)} before training); raise memory.budget_gb")
        elif fixed + per * samples > train_budget:
            fit = max(0.0, (train_budget - fixed) / per) / max(cells, 1)
            plan.problems.append(
                f"memory: LEAS training needs ~{_gb(fixed + per * samples)} (sample_rate "
                f"{pot.sample_rate} of {cells:,} cells, {pot.n_trees} trees x {n} classes) but the "
                f"budget leaves {_gb(max(train_budget, 0))}; lower potential.sample_rate to about "
                f"{fit:.2g} or fewer, or raise memory.budget_gb")
        unsupported = [name for name, on in (("potential.per_transition", pot.per_transition),
                                             ("potential.neighbourhood_drivers",
                                              pot.neighbourhood_drivers is not None))
                       if on]
        if sp.path == "large" and unsupported:
            plan.problems.append(f"memory: LEAS needs the large-raster path, which does not support "
                                 f"{', '.join(unsupported)} yet")

    if isinstance(pot, ANNConfig):
        try:
            nj = len(list_drivers(pot.drivers))
        except Exception:
            nj = 0
        # The float64 driver stack, the maps, one feature block, the sample and the bands.
        normal = cells * (8 * nj + 8 * n + 16) + pot.sample_rate * cells * 8 * (nj + 2 * n)
        plan.stages["ann"] = StagePlan("ann", "normal", int(normal), int(normal))
        if mem.mode == "auto" and normal > budget:
            plan.problems.append(f"memory: the ann potential needs ~{_gb(normal)} but the budget is "
                                 f"{_gb(budget)}, and it has no large-raster path yet")

    if isinstance(cfg.allocation, InertiaCAConfig):
        # Float64 probabilities, start/working maps and the restriction map.
        normal = cells * (8 * n + 4)
        plan.stages["inertia"] = StagePlan("inertia", "normal", int(normal), int(normal))
        if mem.mode == "auto" and normal > budget:
            plan.problems.append(f"memory: the inertia allocator needs ~{_gb(normal)} but the "
                                 f"budget is {_gb(budget)}, and it has no large-raster path yet")
        if cfg.validate_.observed is not None:
            choose("evaluate", cells * 64, strip * 64)
        return plan

    pair = isinstance(pot, LEASConfig) and pot.per_transition
    rows = n if pair else 1
    if isinstance(pot, LEASConfig):
        b = 8 if pot.high_precision else 1
    elif isinstance(pot, PrecomputedPotentialConfig):
        try:
            b = _itemsize(_raster.raster_info(pot.bands[0]).dtype)
        except Exception:
            b = 8
    else:
        b = 8
    normal = cars_normal_bytes(cells, n, rows, b)
    threads = cfg.allocation.threads
    tiles = 4 * threads if threads > 1 else 1
    large = strip * 16 + tiles * TILE * TILE * 16 + 64 * 1024 ** 2
    scratch = cells * (rows * n * b + 4)
    sp = choose("cars", normal, large, threads=threads, scratch_bytes=scratch)
    if sp.path == "large":
        sp.note = ("tiles on one thread" if threads == 1 else
                   f"tiles in parallel on {threads} threads (propose, then accept)")
        problems = []
        if getattr(pot, "rescale", "none") != "none":
            problems.append("potential.rescale")
        if cfg.snapshots.every is not None:
            problems.append("snapshots")
        if problems:
            plan.problems.append(f"memory: CARS needs the large-raster path, which does not support "
                                 f"{', '.join(problems)} yet")
    else:
        sp.scratch_bytes = 0

    if cfg.validate_.observed is not None:
        choose("evaluate", cells * 64, strip * 64)

    need_scratch = sum(s.scratch_bytes for s in plan.stages.values() if s.path == "large")
    if need_scratch:
        where = plan.scratch
        probe = where
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(probe).free
        except OSError:
            free = None
        if free is not None and free < need_scratch:
            plan.problems.append(f"memory: the large-raster CARS path needs ~{_gb(need_scratch)} of "
                                 f"scratch disk in {where} but only {_gb(free)} is free; set "
                                 "memory.scratch to a larger disk")
    return plan


def cars_normal_bytes(cells: int, n: int, rows: int, itemsize: int) -> int:
    """Peak of the in-memory CARS path: float64 potentials (and the pair working copy), the raw
    bands while they load, four maps and the visiting order."""
    pair = rows > 1
    return int(cells * (rows * n * (8 + itemsize) + (n * 8 if pair else 0) + 13))


def recheck_cars(plan: MemoryPlan, cfg: ExperimentConfig, bands) -> bool:
    """Re-estimate CARS from the potential files it is about to read; True when the large path is
    now needed (logged, and recorded in the plan)."""
    import logging

    if plan.mode != "auto":
        return plan.large("cars")
    flat = [q for row in bands for q in row] if bands and isinstance(bands[0], (list, tuple)) \
        else list(bands)
    rows = len(bands) if flat and len(flat) != len(bands) else 1
    try:
        cells = _cells(_raster.raster_info(cfg.allocation.start).grid)
        itemsize = _itemsize(_raster.raster_info(flat[0]).dtype)
    except Exception:
        return plan.large("cars")
    need = cars_normal_bytes(cells, len(cfg.classes), rows, itemsize)
    sp = plan.stages.get("cars")
    if sp is not None:
        sp.normal_bytes = need
    if need <= plan.budget:
        return False
    if sp is not None:
        sp.path = "large"
        sp.note = "switched at the CARS start: the potentials need more than planned"
    logging.getLogger(__name__).info(
        "memory: CARS takes the large-raster path (potentials need ~%s, budget %s)",
        _gb(need), _gb(plan.budget))
    return True
