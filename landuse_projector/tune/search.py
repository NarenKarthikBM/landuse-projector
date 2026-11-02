"""The search loop of ``lup tune``: seeded random trials, then local refinement; resumable.

Trials ``1..n_random`` are random points (``sample``), drawn up front in order. Trials
``n_random+1..n_random+n_local`` perturb a parent taken in turn from the current top ``top_k``
done trials (score descending, ties to the lower index). Trial ``i`` runs its experiment with seed
``cfg.seed + i``. Every finished trial is appended to ``trials.csv`` and flushed before the next.

Resume: a rerun replays the same rng draws in the same order, whether or not a trial is skipped,
and skips every trial already in ``trials.csv``; parents come from the merged old and new results.
A row is matched to its regenerated proposal by **string equality of the formatted value** (see
:func:`_fmt`): floats are written with ``repr`` (shortest exact round-trip), ints with ``str``,
and choices with ``str`` of the configured value. A mismatch means the config changed.
"""

from __future__ import annotations

import csv
import math
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from landuse_projector.config import ExperimentConfig
from landuse_projector.tune.config import TuneConfig
from landuse_projector.tune.objective import TrialResult, evaluate_point
from landuse_projector.tune.space import Param, perturb, sample

__all__ = ["TRIALS_CSV", "TuneResult", "clear_tune_outputs", "run_tune"]

TRIALS_CSV = "trials.csv"
FIXED_COLUMNS = ("trial", "phase", "status", "score", "fom_mean", "fom_sd", "shape_penalty",
                 "churn", "n_done", "seconds", "error")


@dataclass
class TuneResult:
    config: TuneConfig
    trials: list[TrialResult]
    best: TrialResult | None
    notes: list[str] = field(default_factory=list)


def _changed(where: str) -> ValueError:
    return ValueError(f"trials.csv does not match this config ({where}); config changed since "
                      "the trials were run, use a new output folder")


def _fmt(v: Any) -> str:
    """The trials.csv form of a value: ``repr`` for floats (exact round-trip), else ``str``."""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return "" if v is None else str(v)


def _row(r: TrialResult, phase: str, space: list[Param]) -> list[str]:
    fixed = [r.index, phase, r.status, r.score, r.fom_mean, r.fom_sd, r.shape_penalty, r.churn,
             r.n_done, r.seconds, r.error]
    return [_fmt(v) for v in fixed] + [_fmt(r.point[p.key]) for p in space]


def _load(path: Path, header: list[str]) -> dict[int, dict[str, str]]:
    """Rows of an existing trials.csv by trial index; refuses a different header."""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        found = next(reader, None)
        if found is None:
            return {}
        if found != header:
            raise _changed("columns")
        rows: dict[int, dict[str, str]] = {}
        for values in reader:
            if not values:
                continue
            if len(values) != len(header):
                raise ValueError(f"{path}: a row has {len(values)} fields, expected "
                                 f"{len(header)}; the file is damaged")
            row = dict(zip(header, values, strict=True))
            idx = int(row["trial"])
            if idx in rows:
                raise ValueError(f"{path}: trial {idx} appears twice")
            rows[idx] = row
    return rows


def _from_row(row: dict[str, str], point: dict[str, Any]) -> TrialResult:
    return TrialResult(int(row["trial"]), point, float(row["score"]), float(row["fom_mean"]),
                       float(row["fom_sd"]), float(row["shape_penalty"]), int(row["n_done"]),
                       row["status"], row["error"] or None, float(row["seconds"]),
                       float(row["churn"]))


def _rank_key(t: TrialResult) -> tuple[float, int]:
    return (-t.score, t.index)


def clear_tune_outputs(output: Path) -> None:
    """Delete ``trials.csv`` and the ``trial_NNN`` folders in ``output``; nothing else."""
    output = Path(output)
    (output / TRIALS_CSV).unlink(missing_ok=True)
    if output.is_dir():
        for d in output.iterdir():
            if d.is_dir() and not d.is_symlink() and re.fullmatch(r"trial_\d+", d.name):
                shutil.rmtree(d)


def _evaluate_safe(evaluate: Callable[..., TrialResult], cfg: TuneConfig, base: ExperimentConfig,
                   period: Any, output: Path, index: int, point: dict[str, Any]) -> TrialResult:
    """One trial; an exception or a non-finite score becomes a failed result, never an error."""
    start = time.perf_counter()
    try:
        res = evaluate(base, period, point, cfg.repeats, cfg.seed + index, cfg.shape_weight,
                       output, index, keep_maps=cfg.keep_maps, churn_weight=cfg.churn_weight)
    except Exception as e:  # a trial failure must not stop the search
        return TrialResult(index, point, -math.inf, math.nan, math.nan, math.nan, 0, "failed",
                           f"{type(e).__name__}: {e}", time.perf_counter() - start, math.nan)
    if res.status == "done" and not math.isfinite(res.score):
        res = replace(res, status="failed", score=-math.inf, error="non-finite score")
    return res


def _run_optuna(cfg: TuneConfig, evaluate: Callable[..., TrialResult]) -> TuneResult:
    try:
        import optuna
    except ImportError as e:
        raise ValueError("search: optuna needs the optional package; run "
                         "pip install landuse-projector[tune]") from e
    base = ExperimentConfig.from_yaml(cfg.experiment)
    space = cfg.space_params(len(base.classes), base)
    period = cfg.tune_period()
    output = Path(cfg.output)
    path = output / TRIALS_CSV
    if path.exists():
        raise ValueError(f"{path} exists; search: optuna cannot resume, use --overwrite or a "
                         "new output folder")
    output.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg.seed))
    results: list[TrialResult] = []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(list(FIXED_COLUMNS) + [p.key for p in space])
        f.flush()
        for index in range(1, cfg.n_random + cfg.n_local + 1):
            trial = study.ask()
            point: dict[str, Any] = {}
            for p in space:
                if p.kind == "choice":
                    point[p.key] = trial.suggest_categorical(p.key, list(p.choices))
                elif p.kind == "int":
                    point[p.key] = trial.suggest_int(p.key, int(p.low), int(p.high), log=p.log)
                else:
                    point[p.key] = trial.suggest_float(p.key, p.low, p.high, log=p.log)
            res = _evaluate_safe(evaluate, cfg, base, period, output, index, point)
            if res.status == "done":
                study.tell(trial, res.score)
            else:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            writer.writerow(_row(res, "optuna", space))
            f.flush()
            results.append(res)
    done = [t for t in results if t.status == "done"]
    return TuneResult(cfg, results, min(done, key=_rank_key) if done else None, [])


def run_tune(cfg: TuneConfig,
             evaluate: Callable[..., TrialResult] = evaluate_point) -> TuneResult:
    """Run (or resume) the search in ``cfg.output``; ``evaluate`` is injectable for tests."""
    if cfg.search == "optuna":
        return _run_optuna(cfg, evaluate)
    base = ExperimentConfig.from_yaml(cfg.experiment)
    space = cfg.space_params(len(base.classes), base)
    period = cfg.tune_period()
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / TRIALS_CSV
    header = list(FIXED_COLUMNS) + [p.key for p in space]
    old = _load(path, header)
    last = cfg.n_random + cfg.n_local
    notes: list[str] = []
    if any(i < 1 or i > last for i in old):
        notes.append(f"trials.csv has trials outside 1..{last}; they are kept in the file but "
                     "left out of this result")

    rng = np.random.default_rng(cfg.seed)
    results: list[TrialResult] = []

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        if f.tell() == 0:  # a new (or empty) file; append mode starts at the end
            writer.writerow(header)
            f.flush()

        def run(index: int, phase: str, point: dict[str, Any]) -> None:
            if index in old:
                row = old[index]
                expected = [_fmt(point[p.key]) for p in space]
                if row["phase"] != phase or [row[p.key] for p in space] != expected:
                    raise _changed(f"trial {index}")
                results.append(_from_row(row, point))
                return
            res = _evaluate_safe(evaluate, cfg, base, period, output, index, point)
            writer.writerow(_row(res, phase, space))
            f.flush()
            results.append(res)

        points = [sample(space, rng) for _ in range(cfg.n_random)]
        for i, point in enumerate(points, start=1):
            run(i, "random", point)

        for i in range(1, cfg.n_local + 1):
            top = sorted((t for t in results if t.status == "done"), key=_rank_key)[:cfg.top_k]
            if not top:
                notes.append("refinement skipped: no random trial finished")
                break
            parent = top[(i - 1) % len(top)]
            run(cfg.n_random + i, "local", perturb(space, parent.point, rng))

    done = [t for t in results if t.status == "done"]
    best = min(done, key=_rank_key) if done else None
    return TuneResult(cfg, results, best, notes)
