"""Experiment pipeline: the standard workflow for N replicates, with a log and a provenance record.

Order: preflight (every input problem at once, before anything is written: map data types,
grids, class codes, driver grids, potential bands, the viz extra) -> provisional
``provenance.json`` (status "running") and ``run.log`` -> land expansion t0 -> t1 in ``shared/``
(edge rule on) -> convert it to uchar when unchanged cells are nodata (with
``calibration.periods``: one ``expansion_p<i>`` map per period instead) -> demand -> for each
replicate ``run_NNN``: potential (per run, or once in ``shared/`` when ``replicate_potential`` is
False) -> allocation -> metrics.

Replicate ``r`` (1-based) takes its two seeds (potential, allocation) from
``np.random.SeedSequence(seed).spawn(runs)[r - 1].generate_state(2)``. A potential fitted once uses
replicate 1's potential seed, so ``runs: 1`` gives the same map either way.

``potential_seconds`` in ``summary.csv`` is the wall-clock time of the potential step. It is the one
non-deterministic column; the maps and every other column stay identical for the same config and
seed.

Output layout::

    <output>/run.log              log of the run, lines tagged [setup], [shared], [run <r>]
    <output>/provenance.json      status, times, versions, git, resolved config, replicates, files
    <output>/summary.csv          one row per replicate
    <output>/shared/maps/         expansion.tif (expansion_p<i>.tif); the potential when shared
    <output>/shared/model/        model tables of a shared potential
    <output>/shared/drivers/      neighbourhood drivers
    <output>/run_001/maps/        potential_<k>_<class>.tif, simulated_<stage>.tif
    <output>/run_001/model/       driver_importance.csv, training.csv (or pair_fits.csv),
                                  transitions.csv
    <output>/run_001/validation/  metrics.csv, confusion.csv (only with validate.observed)
    <output>/run_001/snapshots/   PNGs (and a GIF) every snapshots.every iterations

The pipeline owns ``shared/``, ``run_NNN/``, ``run.log``, ``provenance.json`` and ``summary.csv``:
replacing a previous run (``overwrite=True``) deletes them, plus the files its record lists (an
old-layout ``run_record.json`` and ``runs.csv`` included); other files in ``<output>`` are kept.
"""
from __future__ import annotations

import contextvars
import csv
import datetime as _dt
import importlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from pathlib import Path
from typing import Any, Literal

import numpy as np
import rasterio

from landuse_projector import __version__, outputs, registry
from landuse_projector import demand as demand_mod
from landuse_projector.config import (
    ANNConfig,
    DemandFromMap,
    ExperimentConfig,
    LEASConfig,
    PrecomputedPotentialConfig,
)
from landuse_projector.evaluate.blockwise import (
    class_codes,
    kappa_files,
    score_run_files,
    transition_counts_files,
)
from landuse_projector.evaluate.kappa import kappa, kappa_arrays
from landuse_projector.evaluate.scorecard import score_run
from landuse_projector.io.raster import Grid, raster_info, read_raster
from landuse_projector.memory import MemoryPlan, plan_memory
from landuse_projector.potential.drivers import list_drivers
from landuse_projector.potential.rescale import rescale_bands
from landuse_projector.prep.convert import convert_to_uchar
from landuse_projector.prep.expansion import land_expansion
from landuse_projector.rng import make_stream

__all__ = ["Experiment", "ExperimentResult", "RunContext", "RunOutcome", "score_against_observed"]

log = logging.getLogger(__name__)

SHARED = outputs.SHARED
LOG_FORMAT = "%(asctime)s %(levelname)s [%(scope)s] %(message)s"
_LOGGERS = ("landuse_projector", outputs.PROGRESS_LOGGER)
_scope: contextvars.ContextVar[str] = contextvars.ContextVar("lup_scope", default="setup")
_RUN_DIR = re.compile(r"run_[0-9]{3}")
_VERSION_DISTS = ("numpy", "scikit-learn", "numba", "rasterio", "pydantic")


@dataclass
class RunContext:
    """What a potential / allocation method needs to know about the run it is part of.

    ``index`` is the 1-based replicate, or 0 for a potential fitted once in ``shared/`` (then
    ``run_dir`` is ``shared_dir``). Methods write rasters under ``maps_dir`` and model tables under
    ``model_dir``; ``validation_dir`` is where the pipeline puts the metrics. ``expansion_map``
    is the map LEAS trains on in expansion mode (None when no expansion map was made). With
    ``calibration.periods``, ``expansion_maps`` holds every period's expansion map with its
    weight (LEAS pools them) and ``expansion_map`` is the first one; otherwise ``expansion_maps``
    is None. ``config_dir`` is the YAML file's folder (None for a config built in Python). An
    allocator may put ``"iterations"`` and ``"stop_reason"`` in ``stats``.
    """

    index: int
    seed_potential: int
    seed_allocation: int
    run_dir: Path
    shared_dir: Path
    expansion_map: Path | None
    on_iteration: Callable | None = None
    config_dir: Path | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    expansion_maps: list[tuple[Path, float]] | None = None
    memory: MemoryPlan | None = None

    def large(self, stage: str) -> bool:
        """Whether ``stage`` takes its large-raster path (see :mod:`landuse_projector.memory`)."""
        return self.memory is not None and self.memory.large(stage)

    @property
    def maps_dir(self) -> Path:
        return self.run_dir / outputs.MAPS

    @property
    def model_dir(self) -> Path:
        return self.run_dir / outputs.MODEL

    @property
    def validation_dir(self) -> Path:
        return self.run_dir / outputs.VALIDATION


@dataclass
class RunOutcome:
    """One replicate. ``seed`` is its allocation seed; ``metrics`` holds numbers only."""

    index: int
    seed: int
    status: Literal["done", "failed"]
    error: str | None
    map_path: Path | None
    metrics: dict[str, float] = field(default_factory=dict)
    stop_reason: str | None = None


@dataclass
class ExperimentResult:
    output: Path
    runs: list[RunOutcome]

    @property
    def failed(self) -> list[RunOutcome]:
        return [r for r in self.runs if r.status == "failed"]


def _replicate_seeds(seed: int, runs: int) -> list[tuple[int, int]]:
    return [tuple(int(v) for v in ss.generate_state(2))
            for ss in np.random.SeedSequence(seed).spawn(runs)]


def _period_maps(cfg: ExperimentConfig) -> list[tuple[str, Path]]:
    """``(label, path)`` of every ``calibration.periods`` map; labels count periods from 1."""
    out: list[tuple[str, Path]] = []
    for i, p in enumerate(cfg.calibration.periods or [], 1):
        out += [(f"calibration.periods[{i}].t0", p.t0), (f"calibration.periods[{i}].t1", p.t1)]
    return out


def _input_maps(cfg: ExperimentConfig) -> list[Path]:
    maps = [cfg.calibration.t0, cfg.calibration.t1, cfg.allocation.start]
    maps += [p for _, p in _period_maps(cfg)]
    if isinstance(cfg.demand, DemandFromMap):
        maps.append(cfg.demand.map)
    if cfg.validate_.observed is not None:
        maps.append(cfg.validate_.observed)
    return list(dict.fromkeys(maps))


def _class_code_problems(cfg: ExperimentConfig, skip: set[Path] = frozenset()) -> list[str]:
    """Input maps with a code that is neither a class nor nodata (one line per map)."""
    allowed = set(cfg.classes)
    problems = []
    for path in _input_maps(cfg):
        if path in skip:
            continue
        try:
            codes, nodata = class_codes(path)       # row strips: never a full map
        except Exception as e:
            problems.append(f"{path}: cannot read ({type(e).__name__}: {e})")
            continue
        bad = [c.item() for c in codes if c not in allowed]
        if bad:
            problems.append(f"{path}: codes {bad} are not in classes {sorted(allowed)} "
                            f"(nodata {nodata})")
    return problems


def _meta(path: Path) -> tuple[Grid, str]:
    """Grid and data type of a raster, from its header only (no pixel data is read)."""
    with rasterio.open(path) as ds:
        return Grid(ds.width, ds.height, ds.transform, ds.crs), ds.dtypes[0]


def preflight(cfg: ExperimentConfig) -> None:
    """Check every input before any work; raise one ValueError that lists all problems found
    (:func:`preflight_problems`)."""
    problems = preflight_problems(cfg)
    if problems:
        raise ValueError(f"{len(problems)} input problem(s), nothing was run:\n"
                         + "\n".join(f"  - {q}" for q in problems))


def preflight_problems(cfg: ExperimentConfig) -> list[str]:
    """Every input problem of ``cfg``, one line each; empty when the inputs are fine.

    Land-use maps (t0, t1, the ``calibration.periods`` maps, start, observed) and the restriction
    map must be uint8 on the grid of ``allocation.start``; LEAS drivers on the grid of the map LEAS
    trains on (calibration t1, from which the expansion map is made); precomputed bands must exist
    on the start grid; snapshots need matplotlib. Then every land-use map's codes are checked
    against ``classes``.
    """
    problems: list[str] = []
    unreadable: set[Path] = set()
    start = cfg.allocation.start
    start_grid: Grid | None = None
    try:
        start_grid = _meta(start)[0]
    except Exception as e:
        problems.append(f"allocation.start {start}: cannot read ({type(e).__name__}: {e})")
        unreadable.add(start)

    def on_grid(label: str, path: Path, ref: Grid | None, ref_label: str, dtype: bool) -> None:
        try:
            grid, dt = _meta(path)
        except Exception as e:
            problems.append(f"{label} {path}: cannot read ({type(e).__name__}: {e})")
            unreadable.add(path)
            return
        if dtype and dt != "uint8":
            problems.append(f"{label} {path}: data type {dt}, but land-use and restriction maps "
                            "must be uint8 (unsigned char); convert it with `lup convert`")
        if ref is not None and not grid.same_as(ref):
            problems.append(f"{label} {path}: not on the grid of {ref_label} (size, transform or CRS "
                            "differ)")

    maps = [("calibration.t0", cfg.calibration.t0), ("calibration.t1", cfg.calibration.t1),
            ("allocation.start", start)]
    maps += _period_maps(cfg)
    if cfg.validate_.observed is not None:
        maps.append(("validate.observed", cfg.validate_.observed))
    if cfg.allocation.restrict is not None:
        maps.append(("allocation.restrict", cfg.allocation.restrict))
    for label, path in maps:
        if label == "allocation.start" and start_grid is None:
            continue
        on_grid(label, path, start_grid, "allocation.start", dtype=True)

    pot = cfg.potential
    if isinstance(pot, LEASConfig):
        train = cfg.calibration.t1
        try:
            train_grid: Grid | None = _meta(train)[0]
        except Exception:
            train_grid = None          # already reported above
        try:
            drivers = list_drivers(pot.drivers)
        except Exception as e:
            problems.append(f"potential.drivers {pot.drivers}: {type(e).__name__}: {e}")
            drivers = []
        for d in drivers:
            on_grid("driver", d, train_grid, f"the LEAS training map {train}", dtype=False)
        for name, f in pot.future_drivers.items():
            on_grid(f"future driver {name}", f, train_grid, f"the LEAS training map {train}",
                    dtype=False)
    elif isinstance(pot, ANNConfig):
        train = {"start": start, "t0": cfg.calibration.t0, "t1": cfg.calibration.t1}[pot.train_map]
        try:
            drivers = list_drivers(pot.drivers)
        except Exception as e:
            problems.append(f"potential.drivers {pot.drivers}: {type(e).__name__}: {e}")
            drivers = []
        train_grid = start_grid if pot.train_map == "start" else None
        if train_grid is None and pot.train_map != "start":
            try:
                train_grid = _meta(train)[0]
            except Exception:
                train_grid = None          # already reported above
        for d in drivers:
            on_grid("driver", d, train_grid, f"the ANN training map {train}", dtype=False)
    elif isinstance(pot, PrecomputedPotentialConfig):
        for k, b in enumerate(pot.bands, 1):
            if not Path(b).is_file():
                problems.append(f"potential band {k} {b}: file not found")
            else:
                on_grid(f"potential band {k}", b, start_grid, "allocation.start", dtype=False)

    if cfg.snapshots.every is not None:
        try:
            importlib.import_module("matplotlib")
        except ImportError:
            from landuse_projector.viz import _NEED_VIZ
            problems.append(f"snapshots.every is set: {_NEED_VIZ}")

    problems += _class_code_problems(cfg, skip=unreadable)
    if start_grid is not None:
        problems += plan_memory(cfg).problems
    return problems


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version(),
                                  "landuse_projector": __version__}
    for dist in _VERSION_DISTS:
        try:
            out[dist] = _dist_version(dist)
        except PackageNotFoundError:
            out[dist] = None
    return out


def _git_state() -> dict[str, Any]:
    """``git_commit`` and ``git_dirty`` (tracked files only) when the package is in a git checkout."""
    here = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"git_commit": commit, "git_dirty": dirty}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _pipeline_dirs(output: Path) -> list[Path]:
    """The folders the pipeline owns: ``shared/`` and ``run_NNN/``."""
    if not output.is_dir():
        return []
    return sorted(d for d in output.iterdir()
                  if d.is_dir() and (d.name == SHARED or _RUN_DIR.fullmatch(d.name)))


def _written_files(output: Path) -> list[str]:
    """Every file under the pipeline's folders, plus run.log, provenance.json and summary.csv."""
    files = {outputs.LOG, outputs.PROVENANCE, outputs.SUMMARY}
    for d in _pipeline_dirs(output):
        files.update(p.relative_to(output).as_posix() for p in d.rglob("*") if p.is_file())
    return sorted(files)


def _previous_record(output: Path) -> Path | None:
    """``provenance.json``, or an old-layout ``run_record.json``, when the folder holds one."""
    for name in (outputs.PROVENANCE, outputs.LEGACY_RECORD):
        if (output / name).exists():
            return output / name
    return None


def _clear_previous(output: Path, record_path: Path) -> None:
    """Delete what a previous run wrote: the files its record lists, the pipeline's folders and
    its top-level files.

    Other files in ``output`` are kept. A record left by an interrupted run ("running") lists no
    files; its ``shared/`` and ``run_NNN/`` content goes all the same.
    """
    root = output.resolve()
    try:
        files = json.loads(record_path.read_text(encoding="utf-8")).get("files", [])
    except (OSError, ValueError, AttributeError):
        files = []
    for rel in files:
        f = (output / rel).resolve()
        if f.is_relative_to(root) and f != root and f.is_file():   # never outside the output folder
            f.unlink()
    for d in _pipeline_dirs(output):
        shutil.rmtree(d)
    for name in (outputs.LOG, outputs.SUMMARY, outputs.LEGACY_RUNS, outputs.LEGACY_RECORD,
                 outputs.PROVENANCE):
        (output / name).unlink(missing_ok=True)


def _write_record(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")


class _ScopeFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.scope = _scope.get()
        return True


class _UTCFormatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        t = _dt.datetime.fromtimestamp(record.created, _dt.timezone.utc)
        return t.isoformat(timespec="milliseconds")


class _RunLog:
    """``run.log`` for the duration of a run: a file handler on the package and progress loggers
    (both at INFO), and Python warnings copied into it. Everything is restored on exit."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self) -> _RunLog:
        self.handler = logging.FileHandler(self.path, mode="w", encoding="utf-8")
        self.handler.setFormatter(_UTCFormatter(LOG_FORMAT))
        self.handler.addFilter(_ScopeFilter())
        self.saved = []
        for name in _LOGGERS:
            lg = logging.getLogger(name)
            # Our handler would stop logging's last-resort stderr output; keep it when it applied.
            extra = logging.lastResort if (not lg.hasHandlers() and logging.lastResort) else None
            self.saved.append((lg, lg.level, extra))
            lg.setLevel(logging.INFO)
            lg.addHandler(self.handler)
            if extra is not None:
                lg.addHandler(extra)
        self.token = _scope.set("setup")
        self.showwarning = warnings.showwarning
        previous = self.showwarning

        def show(message, category, filename, lineno, file=None, line=None):
            log.warning("%s: %s", category.__name__, message)
            previous(message, category, filename, lineno, file, line)
        warnings.showwarning = show
        return self

    def __exit__(self, *exc) -> None:
        warnings.showwarning = self.showwarning
        _scope.reset(self.token)
        for lg, level, extra in self.saved:
            lg.removeHandler(self.handler)
            if extra is not None:
                lg.removeHandler(extra)
            lg.setLevel(level)
        self.handler.close()


def _scored_maps(cfg: ExperimentConfig, sim: str | Path):
    """Start, observed and simulated rasters (the start one reused when ``sim`` is the start map)."""
    if cfg.validate_.observed is None:
        raise ValueError("validate.observed is not set")
    start = read_raster(cfg.allocation.start)
    truth = read_raster(cfg.validate_.observed)
    sim_map = start if Path(sim) == Path(cfg.allocation.start) else read_raster(sim)
    return start, truth, sim_map


def _score(cfg: ExperimentConfig, start, truth, sim_map) -> dict[str, float]:
    t = start.grid.transform
    return score_run(start.data, truth.data, sim_map.data, len(cfg.classes), start.nodata,
                     abs(t.a * t.e), cfg.validate_.resolutions)


def score_against_observed(cfg: ExperimentConfig, sim: str | Path) -> dict[str, float]:
    """``score_run`` of the map ``sim`` against ``cfg.validate_.observed``, started from
    ``cfg.allocation.start``: classes 1..len(classes), the start map's nodata, cell area from the
    start map's transform and ``validate_.resolutions``.
    """
    return _score(cfg, *_scored_maps(cfg, sim))


def _run_entry(o: RunOutcome | None, r: int, seeds: tuple[int, int]) -> dict[str, Any]:
    """One replicate in provenance.json; ``o`` is None before it has run."""
    m = o.metrics if o is not None else {}
    return {"run": r, "seed_potential": seeds[0], "seed_allocation": seeds[1],
            "status": "pending" if o is None else o.status,
            "error": None if o is None else o.error,
            "stop_reason": None if o is None else o.stop_reason,
            "iterations": int(m["iterations"]) if "iterations" in m else None,
            "potential_seconds": m.get("potential_seconds")}


class Experiment:
    """A full experiment from one ``ExperimentConfig``."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.memory: MemoryPlan = MemoryPlan(budget=0, mode="normal")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Experiment:
        return cls(ExperimentConfig.from_yaml(path))

    def run(self, overwrite: bool = False, on_iteration: Callable | None = None,
            on_run_end: Callable[[RunOutcome], None] | None = None) -> ExperimentResult:
        """Run every replicate; ``on_run_end`` is called with each replicate's outcome as it ends.

        Inputs are checked first (``preflight``); nothing is written when they have problems.
        ``run.log`` gets the package's log records and the warnings raised during the run; they
        still reach the caller as before.
        """
        cfg = self.config
        out = Path(cfg.output)
        registry.get_potential(cfg.potential.method)   # the names are checked here
        registry.get_allocator(cfg.allocation.method)
        previous = _previous_record(out)
        if previous is not None and not overwrite:
            raise FileExistsError(f"{out} holds a previous run ({previous.name}); to replace it pass "
                                  "overwrite=True (Python) or --overwrite (lup run)")
        preflight(cfg)
        if previous is not None:
            _clear_previous(out, previous)
        self.memory = plan_memory(cfg)

        seeds = _replicate_seeds(cfg.seed, cfg.runs)
        out.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "status": "running",
            "started": _now(),
            "finished": None,
            "versions": _versions(),
            "git_commit": None,
            "git_dirty": None,
            **_git_state(),
            "config": cfg.model_dump(mode="json", by_alias=True),
            "runs": [_run_entry(None, r, sd) for r, sd in enumerate(seeds, 1)],
            "memory_plan": self.memory.record(),
            "files": [],
        }
        record_path = out / outputs.PROVENANCE
        _write_record(record_path, record)     # left as "running" if the process stops early
        with _RunLog(out / outputs.LOG):
            try:
                outcomes = self._replicates(out, seeds, record, on_iteration, on_run_end)
            except Exception:
                log.error("experiment stopped", exc_info=True)
                record.update(status="failed", finished=_now(), files=_written_files(out))
                _write_record(record_path, record)
                raise
        record.update(
            status="failed" if all(o.status == "failed" for o in outcomes) else "done",
            finished=_now(),
            runs=[_run_entry(o, o.index, seeds[o.index - 1]) for o in outcomes],
            files=_written_files(out),
        )
        _write_record(record_path, record)
        return ExperimentResult(out, outcomes)

    def _replicates(self, out: Path, seeds: list[tuple[int, int]], record: dict[str, Any],
                    on_iteration: Callable | None,
                    on_run_end: Callable[[RunOutcome], None] | None) -> list[RunOutcome]:
        """Expansion, demand, potential and allocation for every replicate, then summary.csv."""
        cfg = self.config
        potential_fn = registry.get_potential(cfg.potential.method)
        allocator_fn = registry.get_allocator(cfg.allocation.method)
        log.info("preflight passed; %d replicate(s), seed %d, output %s", cfg.runs, cfg.seed, out)
        memory = self.memory
        for line in memory.lines():
            log.info("memory: %s", line)
        n = len(cfg.classes)
        shared = out / SHARED

        # 1. Expansion t0 -> t1, or one per calibration period (skipped when nothing uses it).
        pot = cfg.potential
        expansion_map: Path | None = None
        expansion_maps: list[tuple[Path, float]] | None = None
        lulc_mode = isinstance(pot, LEASConfig) and pot.input == "lulc"
        if not lulc_mode and not isinstance(pot, (PrecomputedPotentialConfig, ANNConfig)):
            _scope.set("shared")

            def expansion(t0: Path, t1: Path, name: str) -> Path:
                big = memory.large("expansion")
                m = land_expansion([t0, t1], shared / outputs.MAPS / name, edge_offbyone=True,
                                   large=big)[0]
                if isinstance(pot, LEASConfig) and pot.expansion_unchanged == "nodata":
                    # the uchar map under the final name
                    os.replace(convert_to_uchar(m, m.parent, large=big), m)
                log.info("expansion map %s from %s -> %s", m.name, Path(t0).name, Path(t1).name)
                return m

            periods = cfg.calibration.periods
            if periods is None:
                expansion_map = expansion(cfg.calibration.t0, cfg.calibration.t1,
                                          outputs.expansion_name())
            else:
                expansion_maps = [(expansion(p.t0, p.t1, outputs.expansion_name(i)), p.weight)
                                  for i, p in enumerate(periods, 1)]
                expansion_map = expansion_maps[0][0]

        # 2. Demand.
        _scope.set("setup")
        if isinstance(cfg.demand, DemandFromMap):
            target = demand_mod.from_map(cfg.demand.map, n)
        else:
            target = demand_mod.from_table(cfg.demand.counts, n)
        start_counts = target
        if cfg.demand.stages:
            start_map = getattr(cfg.allocation, "start", None)
            if start_map is None:
                raise ValueError("demand.stages needs an allocation method with a start map")
            start_counts = demand_mod.from_map(start_map, n)
        stages, why = cfg.demand.stages, None
        if stages == "auto":
            calib = transition_counts_files(cfg.calibration.t0, cfg.calibration.t1, n)
            stages, why = demand_mod.auto_stages(start_counts, target, calib,
                                                 getattr(cfg.allocation, "transition_matrix", [[1] * n] * n))
            log.info("demand.stages auto: %s", why)
        demand = demand_mod.staged_rows(start_counts, target, stages)
        log.info("demand: %d stage(s), rows %s", len(demand), demand)
        if cfg.demand.stages is not None:
            record["demand_stages"] = {
                "stages": [s if isinstance(s, dict) else s.model_dump() for s in stages],
                "why": why, "rows": demand}

        def context(index: int, run_dir: Path) -> RunContext:
            sp, sa = seeds[max(index, 1) - 1]
            return RunContext(index=index, seed_potential=sp, seed_allocation=sa, run_dir=run_dir,
                              shared_dir=shared, expansion_map=expansion_map,
                              on_iteration=on_iteration, config_dir=cfg.config_dir,
                              expansion_maps=expansion_maps, memory=memory)

        def potential(ctx: RunContext) -> list:
            bands = list(potential_fn(cfg, ctx))
            mode = getattr(cfg.potential, "rescale", "none")
            if mode != "none":
                bands = rescale_bands(bands, mode, ctx.maps_dir, cfg.classes)
            return bands

        # 3. Potential fitted once, when not replicated.
        shared_bands: list[Path] | None = None
        shared_error: str | None = None
        shared_seconds = 0.0
        if not cfg.replicate_potential:
            _scope.set("shared")
            try:
                t0 = time.perf_counter()
                shared_bands = potential(context(0, shared))
                shared_seconds = time.perf_counter() - t0
                log.info("shared potential done in %.2f s", shared_seconds)
            except Exception as e:
                log.error("shared potential failed", exc_info=True)
                shared_error = f"{type(e).__name__}: {e}"

        # 4. Replicates.
        outcomes = []
        for r in range(1, cfg.runs + 1):
            _scope.set(f"run {r}")
            ctx = context(r, out / f"run_{r:03d}")
            try:
                if shared_error is not None:
                    raise _SharedFailure(shared_error)
                ctx.maps_dir.mkdir(parents=True, exist_ok=True)
                if shared_bands is not None:
                    bands, seconds = shared_bands, shared_seconds
                else:
                    t0 = time.perf_counter()
                    bands = potential(ctx)
                    seconds = time.perf_counter() - t0
                    log.info("potential done in %.2f s", seconds)
                sim = Path(allocator_fn(cfg, ctx, bands, demand))
                metrics, confusion = (self._metrics_large(ctx, sim) if memory.large("evaluate")
                                      else self._metrics(ctx, sim))
                if confusion is not None:
                    outputs.write_metrics(ctx.validation_dir / "metrics.csv",
                                          {k: v for k, v in metrics.items() if k != "iterations"})
                    outputs.write_confusion(ctx.validation_dir / "confusion.csv", confusion,
                                            cfg.classes)
                metrics["potential_seconds"] = seconds
                stop = ctx.stats.get("stop_reason")
                outcomes.append(RunOutcome(r, ctx.seed_allocation, "done", None, sim, metrics,
                                           None if stop is None else str(stop)))
                log.info("done: %s, stop reason %s, %s", sim.name, stop, ", ".join(
                    f"{k} {metrics[k]:.6g}" for k in ("iterations", "kappa", "oa", "fom")
                    if k in metrics))
            except _SharedFailure as e:
                log.error("run %d failed: %s", r, e)
                outcomes.append(RunOutcome(r, ctx.seed_allocation, "failed", str(e), None))
            except Exception as e:
                log.error("run %d failed", r, exc_info=True)
                outcomes.append(RunOutcome(r, ctx.seed_allocation, "failed",
                                           f"{type(e).__name__}: {e}", None))
            if on_run_end is not None:
                on_run_end(outcomes[-1])

        # 5. summary.csv.
        _scope.set("setup")
        self._write_summary(out / outputs.SUMMARY, outcomes)
        log.info("%d of %d replicate(s) done", sum(o.status == "done" for o in outcomes),
                 len(outcomes))
        return outcomes

    def _metrics(self, ctx: RunContext, sim: Path) -> tuple[dict[str, float], np.ndarray | None]:
        """``iterations`` plus the scorecard (``score_run``) when an observed map is set, and the
        confusion matrix behind the reported Kappa (rows = observed classes; None without an
        observed map).

        With ``kappa_sampling: sampled`` the sampled Kappa goes in ``kappa`` and the census one in
        ``kappa_census``; otherwise ``kappa`` is census. Without an observed map only the transition
        counts start -> simulation are recorded.
        """
        cfg = self.config
        n = len(cfg.classes)
        m: dict[str, float] = {}
        if "iterations" in ctx.stats:
            m["iterations"] = float(ctx.stats["iterations"])
        val = cfg.validate_
        if val.observed is None:
            tm = transition_counts_files(cfg.allocation.start, sim, n)
            for i in range(n):
                for j in range(n):
                    m[f"transition_{i + 1}_{j + 1}"] = tm[i, j]
            return {k: float(v) for k, v in m.items()}, None
        start, truth, sim_map = _scored_maps(cfg, sim)
        score = _score(cfg, start, truth, sim_map)
        m.update(score)
        if val.kappa_sampling == "sampled":
            # Sampled Kappa (its class count is the map maximum).
            kr = kappa(sim, val.observed, sampling="sampled", rate=val.kappa_rate,
                       stream=make_stream("pcg64", ctx.seed_allocation))
            m.update(kappa=kr.kappa, oa=kr.oa, kappa_census=score["kappa"], oa_census=score["oa"])
        else:
            # The same call score_run makes for its census Kappa.
            kr = kappa_arrays(sim_map.data, truth.data, start.nodata, n, sampling="census")
        return {k: float(v) for k, v in m.items()}, kr.matrix.T

    def _metrics_large(self, ctx: RunContext,
                       sim: Path) -> tuple[dict[str, float], np.ndarray | None]:
        """:meth:`_metrics` with the maps read in row strips (the same numbers)."""
        cfg = self.config
        val = cfg.validate_
        if val.observed is None:
            return self._metrics(ctx, sim)       # transition counts only, already in strips
        n = len(cfg.classes)
        m: dict[str, float] = {}
        if "iterations" in ctx.stats:
            m["iterations"] = float(ctx.stats["iterations"])
        start = raster_info(cfg.allocation.start)
        t = start.grid.transform
        score = score_run_files(cfg.allocation.start, val.observed, sim, n, start.nodata,
                                abs(t.a * t.e), val.resolutions)
        m.update(score)
        if val.kappa_sampling == "sampled":
            for name in (sim, val.observed):
                if raster_info(name).dtype != "uint8":
                    raise ValueError(f"{name}: Kappa accepts Byte (uint8) maps only")
            codes, _ = class_codes(val.observed)
            if codes.size == 0:
                raise ValueError("no valid cells")
            kr = kappa_files(sim, val.observed, raster_info(sim).nodata, int(codes.max()),
                             sampling="sampled", rate=val.kappa_rate,
                             stream=make_stream("pcg64", ctx.seed_allocation))
            m.update(kappa=kr.kappa, oa=kr.oa, kappa_census=score["kappa"], oa_census=score["oa"])
        else:
            kr = kappa_files(sim, val.observed, start.nodata, n, sampling="census")
        return {k: float(v) for k, v in m.items()}, kr.matrix.T

    @staticmethod
    def _write_summary(path: Path, outcomes: list[RunOutcome]) -> None:
        keys = list(dict.fromkeys(k for o in outcomes for k in o.metrics))
        head = ["run", "seed", "status", "error", "stop_reason", *keys]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(head)
            for o in outcomes:
                w.writerow([o.index, o.seed, o.status, o.error or "", o.stop_reason or "",
                            *(repr(o.metrics[k]) if k in o.metrics else "" for k in keys)])


class _SharedFailure(Exception):
    """The shared potential failed; every replicate carries its message."""
