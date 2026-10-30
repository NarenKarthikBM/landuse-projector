"""The tuning objective: mean FoM over repeats minus a landscape-shape and a churn penalty.

``score = fom_mean - shape_weight * shape_penalty - churn_weight * churn``. The shape penalty is
the mean, over classes and the four landscape metrics, of the relative gap between the simulation
(mean over runs) and the target map, each term capped at 1 (after Li et al. 2013). ``churn`` is the
mean over runs of the simulated change in excess of the net change the demand needs (see
:func:`churn`): without it, settings that swap many more cells than needed can win on FoM by
landing some swaps on map noise (seen on multi-year land-cover series).
"""

from __future__ import annotations

import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from landuse_projector.config import ExperimentConfig
from landuse_projector.evaluate.landscape import landscape_metrics
from landuse_projector.io.raster import read_raster
from landuse_projector.pipeline import Experiment
from landuse_projector.tune.space import to_overrides

SHAPE_METRICS = ("patch_count", "mean_patch_area", "largest_patch_index", "edge_density")


@dataclass(frozen=True)
class TunePeriod:
    """The tuning period: calibrate on ``t0``->``t1``, score against ``target`` (not the holdout)."""

    t0: Path
    t1: Path
    target: Path


@dataclass
class TrialResult:
    index: int
    point: dict
    score: float
    fom_mean: float
    fom_sd: float
    shape_penalty: float
    n_done: int
    status: Literal["done", "failed"]
    error: str | None
    seconds: float
    churn: float = 0.0


def shape_penalty(sim: dict[int, dict[str, float]], obs: dict[int, dict[str, float]]) -> float:
    """Mean of ``min(1, |sim - obs| / max(|obs|, 1e-9))`` over the observed classes and metrics."""
    terms = [min(1.0, abs(sim[c][m] - obs[c][m]) / max(abs(obs[c][m]), 1e-9))
             for c in obs for m in SHAPE_METRICS]
    return float(np.mean(terms)) if terms else 0.0


def churn(simulated_changes: float, needed: float) -> float:
    """``max(0, simulated / needed - 1)``: changed cells beyond the net change the demand needs,
    as a multiple of that need (``needed`` = sum over classes of the positive gaps start ->
    target; with nothing needed, every change counts, as if one cell were needed)."""
    return max(0.0, simulated_changes / max(needed, 1) - 1.0)


def build_trial_config(base: ExperimentConfig, period: TunePeriod, point: dict[str, Any],
                       repeats: int, seed: int, output: Path, index: int) -> ExperimentConfig:
    """``base`` with ``point`` applied, set to calibrate on the period and score on its target."""
    cfg = base.with_changes(to_overrides(point, base))
    return cfg.with_changes({
        "calibration": {"t0": period.t0, "t1": period.t1, "periods": None},
        "allocation": {"start": period.t1},
        # A stage plan belongs to the target period's demand, so trials run one stage.
        "demand": {"method": "from_map", "map": period.target, "stages": None},
        "validate": {"observed": period.target},
        "runs": repeats,
        "seed": seed,
        "output": Path(output) / f"trial_{index:03d}",
    })


def evaluate_point(base: ExperimentConfig, period: TunePeriod, point: dict[str, Any],
                   repeats: int, seed: int, shape_weight: float, output: Path, index: int,
                   keep_maps: bool = False, churn_weight: float = 0.0) -> TrialResult:
    """Run one trial (``repeats`` replicates) and score it. Never raises for a failed run."""
    start = time.perf_counter()
    cfg = build_trial_config(base, period, point, repeats, seed, output, index)
    res = Experiment(cfg).run(overwrite=True)
    done = [r for r in res.runs if r.status == "done"]
    if not keep_maps:
        for folder in res.output.glob("run_*"):
            if folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)
    seconds = time.perf_counter() - start
    if not done:
        error = res.runs[0].error if res.runs else "no runs"
        return TrialResult(index, point, -math.inf, math.nan, math.nan, math.nan, 0,
                           "failed", error, seconds, math.nan)
    foms = np.array([r.metrics["fom"] for r in done], dtype=float)
    target = read_raster(period.target)
    t = target.grid.transform
    cell_area = abs(t.a * t.e)
    n = len(cfg.classes)
    obs = landscape_metrics(target.data, range(1, n + 1), cell_area)
    sim = {c: {m: float(np.mean([r.metrics[f"class{c}_{m}"] for r in done]))
               for m in SHAPE_METRICS} for c in range(1, n + 1)}
    penalty = shape_penalty(sim, obs)
    start_counts = np.bincount(np.asarray(read_raster(period.t1).data).ravel(),
                               minlength=n + 1)[1:n + 1]
    target_counts = np.bincount(np.asarray(target.data).ravel(), minlength=n + 1)[1:n + 1]
    needed = float(np.clip(target_counts.astype(np.int64) - start_counts, 0, None).sum())
    excess = float(np.mean([churn(r.metrics["fom_b"] + r.metrics["fom_c"] + r.metrics["fom_d"],
                                  needed) for r in done]))
    fom_mean = float(foms.mean())
    return TrialResult(index, point, fom_mean - shape_weight * penalty - churn_weight * excess,
                       fom_mean, float(foms.std(ddof=1)) if len(foms) > 1 else 0.0, penalty,
                       len(done), "done", None, seconds, excess)
