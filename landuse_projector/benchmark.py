"""Fair test of methods against a holdout map configuration and the holdout guard.

A benchmark runs every method on the same base experiment, scores each run against the holdout
map, and compares each method with the reference (:func:`run_benchmark`). The holdout is read only
by scoring (and the map-error floor) and, when the base experiment asks for it, by
``demand: from_map``; :func:`check_holdout` refuses a holdout that any other input reads.

``BenchmarkConfig.from_yaml`` resolves relative paths (``experiment``, ``holdout``,
``floor_maps``, ``output``) against the benchmark YAML file's folder. Paths inside a method's
overrides resolve against the base experiment's folder (``ExperimentConfig.with_changes``).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats as sps

from landuse_projector import registry
from landuse_projector.config import (
    ConfigPath,
    DemandFromMap,
    DemandTable,
    ExperimentConfig,
    LEASConfig,
    PrecomputedPotentialConfig,
)
from landuse_projector.evaluate.consistency import ReversionResult, reversion_from_paths
from landuse_projector.evaluate.scorecard import null_resolution
from landuse_projector.io.raster import read_raster
from landuse_projector.outputs import LEGACY_RECORD, PROVENANCE
from landuse_projector.pipeline import (
    Experiment,
    RunOutcome,
    preflight_problems,
    score_against_observed,
)
from landuse_projector.potential.drivers import list_drivers

__all__ = ["BenchmarkConfig", "BenchmarkResult", "Comparison", "MethodSpec", "MethodStats",
           "build_method_config", "check_holdout", "compare_methods", "method_stats",
           "run_benchmark"]

DEMAND_FROM_HOLDOUT = "quantity taken from the holdout (true amounts given)"
NO_CHANGE = "no-change"
_METHOD_NAME = re.compile(r"[A-Za-z0-9_.+-]+")


@dataclass(frozen=True)
class MethodSpec:
    """A method under test: its name and the YAML-shaped changes to the base experiment."""

    name: str
    overrides: dict[str, Any] = field(default_factory=dict)


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment: ConfigPath = Field(description="Base experiment YAML every method starts from.")
    holdout: ConfigPath = Field(description="Observed map the runs are scored against; no other "
                                            "input may read it.")
    methods: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {"default": {}}, min_length=1,
        description="Method name -> changes to the base experiment (YAML-shaped; nested mappings "
                    "merge, lists replace, a section whose 'method' changes is replaced).")
    reference: str | None = Field(None, description="Method the others are compared with; None = "
                                                    "the first method.")
    runs: int = Field(30, ge=1, le=100, description="Runs (replicates) per method.")
    resolutions: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: [1, 3, 10], min_length=1,
        description="Block sizes in cells for multi-resolution FoM and agreement.")
    floor_maps: list[ConfigPath] | None = Field(
        None, description="Maps for the map-error floor; None = calibration t0, t1 and the holdout.")
    seed: int = Field(0, ge=0, description="Seed of the bootstrap generator.")
    output: ConfigPath = Field(description="Output folder; each method writes to output/<name>.")

    @model_validator(mode="after")
    def _check_reference(self) -> BenchmarkConfig:
        for name in self.methods:
            if not _METHOD_NAME.fullmatch(name) or name in (".", ".."):
                raise ValueError(f"method name {name!r}: use letters, digits, '_', '.', '+' and "
                                 "'-' only (it names the folder output/<name>)")
            if name == NO_CHANGE:
                raise ValueError(f"method name {NO_CHANGE!r} is reserved for the no-change "
                                 "baseline")
        if self.reference is None:
            self.reference = next(iter(self.methods))
        elif self.reference not in self.methods:
            raise ValueError(f"reference {self.reference!r} is not one of the methods "
                             f"{list(self.methods)}")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchmarkConfig:
        """Load ``path``; relative paths resolve against the YAML file's folder."""
        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a YAML mapping at the top level")
        return cls.model_validate(data, context={"base_dir": path.absolute().parent})

    def method_specs(self) -> list[MethodSpec]:
        """The methods, in the order given."""
        return [MethodSpec(name, dict(ov)) for name, ov in self.methods.items()]


def build_method_config(base: ExperimentConfig, spec: MethodSpec, holdout: Path, runs: int,
                        output: Path) -> ExperimentConfig:
    """``base`` with the method's overrides, scored against ``holdout``, writing to output/<name>."""
    cfg = base.with_changes(spec.overrides)
    return cfg.with_changes({"validate": {"observed": Path(holdout)}, "runs": runs,
                             "output": Path(output) / spec.name})


def _same_file(a: Path, b: Path) -> bool:
    if a.exists() and b.exists():
        return os.path.samefile(a, b)
    return Path(a).resolve() == Path(b).resolve()


def check_holdout(cfg: ExperimentConfig, holdout: Path) -> list[str]:
    """Notes on how ``cfg`` uses ``holdout``; ``ValueError`` when an input other than demand reads it.

    Checked: calibration t0 and t1, every ``calibration.periods`` map, allocation start and
    restriction, the LEAS driver files and future drivers, and precomputed potential bands. Plugin
    methods receive the whole config, the holdout path (``validate.observed``) included, and their
    options have no known paths, so this guard cannot police them.

    The true amounts may be given: ``demand: from_map`` on the holdout, or a demand table equal to
    the holdout's class counts (classes 1..N, nodata excluded), gives the note
    "quantity taken from the holdout (true amounts given)".
    """
    holdout = Path(holdout)
    inputs: list[tuple[str, Path]] = [
        ("calibration.t0", cfg.calibration.t0),
        ("calibration.t1", cfg.calibration.t1),
        ("allocation.start", cfg.allocation.start),
    ]
    for i, period in enumerate(cfg.calibration.periods or [], 1):
        inputs += [(f"calibration.periods[{i}].t0", period.t0),
                   (f"calibration.periods[{i}].t1", period.t1)]
    if cfg.allocation.restrict is not None:
        inputs.append(("allocation.restrict", cfg.allocation.restrict))
    pot = cfg.potential
    if isinstance(pot, LEASConfig):
        try:
            drivers = list_drivers(pot.drivers)
        except (OSError, ValueError):
            drivers = []          # a missing or empty folder is reported by the run's preflight
        inputs += [(f"potential.drivers ({d.name})", d) for d in drivers]
        inputs += [(f"potential.future_drivers[{name}]", p)
                   for name, p in pot.future_drivers.items()]
    elif isinstance(pot, PrecomputedPotentialConfig):
        inputs += [(f"potential.bands[{k}]", Path(b)) for k, b in enumerate(pot.bands, 1)]

    clashes = [label for label, p in inputs if _same_file(Path(p), holdout)]
    if clashes:
        raise ValueError(f"holdout {holdout} is also read as {', '.join(clashes)}; the holdout "
                         "must be used for scoring only")
    notes = []
    if isinstance(cfg.demand, DemandFromMap) and _same_file(Path(cfg.demand.map), holdout):
        notes.append(DEMAND_FROM_HOLDOUT)
    elif isinstance(cfg.demand, DemandTable) and cfg.demand.counts == _class_counts(
            holdout, len(cfg.classes)):
        notes.append(DEMAND_FROM_HOLDOUT)
    return notes


def _class_counts(path: Path, n: int) -> dict[int, int] | None:
    """Cells of each class 1..``n`` in the map at ``path`` (nodata excluded); None if unreadable."""
    try:
        r = read_raster(path)
    except Exception:
        return None                   # an unreadable holdout is reported by the run's preflight
    data = np.asarray(r.data).ravel()
    if r.nodata is not None:
        data = data[data != r.nodata]
    data = data.astype(np.int64)
    counts = np.bincount(data[(data >= 1) & (data <= n)], minlength=n + 1)
    return {k: int(counts[k]) for k in range(1, n + 1)}


BOOTSTRAP_RESAMPLES = 10_000
Verdict = Literal["better", "worse", "no detectable difference", "insufficient runs"]


@dataclass
class MethodStats:
    """Per-metric summary of a method's done runs: mean, sd (ddof=1; 0 for one run) and the 95 %
    t-interval on the mean (NaN for one run)."""

    name: str
    n_done: int
    n_failed: int
    mean: dict[str, float]
    sd: dict[str, float]
    ci95: dict[str, tuple[float, float]]


@dataclass
class Comparison:
    """``method`` against ``reference`` on ``metric``: ``diff`` = mean(method) - mean(reference)."""

    method: str
    reference: str
    metric: str
    diff: float
    ci95: tuple[float, float]
    ref_sd: float
    p_mannwhitney: float
    verdict: Verdict
    within_map_error: bool | None = None


@dataclass
class BenchmarkResult:
    output: Path
    config: BenchmarkConfig
    runs: dict[str, list[RunOutcome]]
    null_scores: dict[str, float]
    stats: dict[str, MethodStats]
    comparisons: list[Comparison]
    null_resolution: dict[str, int | None]
    floor: ReversionResult | None
    notes: list[str]

    def run_counts(self, c: Comparison) -> str:
        """" (<name> n = done/requested; ...)" for each side of ``c`` that had failed runs, else ""."""
        sides = [f"{n} n = {st.n_done}/{st.n_done + st.n_failed}"
                 for n in (c.method, c.reference) if (st := self.stats[n]).n_failed]
        return f" ({'; '.join(sides)})" if sides else ""


def method_stats(name: str, runs: list[RunOutcome]) -> MethodStats:
    """Summary of the done runs in ``runs``; failed runs are only counted."""
    done = [r for r in runs if r.status == "done"]
    keys = list(dict.fromkeys(k for r in done for k in r.metrics))
    mean: dict[str, float] = {}
    sd: dict[str, float] = {}
    ci: dict[str, tuple[float, float]] = {}
    for k in keys:
        x = np.array([r.metrics[k] for r in done if k in r.metrics], dtype=np.float64)
        mean[k] = float(x.mean())
        if x.size < 2:
            sd[k], ci[k] = 0.0, (float("nan"), float("nan"))
            continue
        sd[k] = float(x.std(ddof=1))
        half = float(sps.t.ppf(0.975, x.size - 1)) * sd[k] / np.sqrt(x.size)
        ci[k] = (mean[k] - half, mean[k] + half)
    return MethodStats(name, len(done), len(runs) - len(done), mean, sd, ci)


def compare_methods(a: np.ndarray, ref: np.ndarray, seed: int, metric: str = "fom",
                    method: str = "", reference: str = "") -> Comparison:
    """Compare the run values ``a`` with the reference's ``ref``.

    The 95 % CI of the difference in means is a percentile bootstrap (10,000 resamples of each
    side, generator ``np.random.default_rng(seed)``). Verdict: "better" when the CI excludes 0
    and the difference exceeds the reference's run-to-run sd (ddof=1), "worse" symmetrically,
    otherwise "no detectable difference"; "insufficient runs" when either side has < 2 values or
    any NaN value (e.g. a FoM of 0/0 when nothing changed anywhere).
    The two-sided Mann-Whitney p-value is reported alongside; it does not enter the verdict.
    """
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    nan = float("nan")
    if a.size < 2 or ref.size < 2 or np.isnan(a).any() or np.isnan(ref).any():
        diff = float(a.mean() - ref.mean()) if a.size and ref.size else nan
        ref_sd = float(ref.std(ddof=1)) if ref.size >= 2 else nan
        return Comparison(method, reference, metric, diff, (nan, nan), ref_sd, nan,
                          "insufficient runs")
    diff = float(a.mean() - ref.mean())
    ref_sd = float(ref.std(ddof=1))
    rng = np.random.default_rng(seed)
    boot_a = a[rng.integers(0, a.size, (BOOTSTRAP_RESAMPLES, a.size))].mean(axis=1)
    boot_r = ref[rng.integers(0, ref.size, (BOOTSTRAP_RESAMPLES, ref.size))].mean(axis=1)
    lo, hi = (float(v) for v in np.percentile(boot_a - boot_r, [2.5, 97.5]))
    if np.ptp(np.concatenate([a, ref])) == 0:
        p = 1.0                      # all values equal: the test is undefined and would warn
    else:
        p = float(sps.mannwhitneyu(a, ref, alternative="two-sided").pvalue)
    verdict: Verdict = "no detectable difference"
    if abs(diff) > ref_sd:
        if lo > 0:
            verdict = "better"
        elif hi < 0:
            verdict = "worse"
    return Comparison(method, reference, metric, diff, (lo, hi), ref_sd, p, verdict)


def _previous_results(output: Path) -> list[Path]:
    if not output.is_dir():
        return []
    return sorted(p for name in (PROVENANCE, LEGACY_RECORD) for p in output.glob(f"*/{name}"))


def run_benchmark(cfg: BenchmarkConfig, overwrite: bool = False) -> BenchmarkResult:
    """Run every method ``cfg.runs`` times and compare each with the reference on ``fom``.

    Before any method runs, every method is checked: its experiment is built
    (``build_method_config``, scored at ``cfg.resolutions``), its potential and allocation
    methods are looked up in the registry, its inputs pass the pipeline's preflight and its use of
    the holdout is checked (``check_holdout``); the problems of all methods are raised together as
    one ``ValueError`` naming each method. An output folder holding a previous method's results is
    refused unless ``overwrite``; the map-error floor is computed (a missing or misaligned floor
    map raises ``ValueError``) and the no-change map (the base experiment's ``allocation.start``)
    is scored against the holdout. Then each method runs through ``Experiment`` into
    ``output/<name>``. A method's null resolution is the smallest resolution where its mean
    ``agree_r<f>`` beats the no-change one (None, also when it has no done run). The map-error
    floor is the reverting-change share of ``floor_maps`` (default: calibration t0, t1, holdout),
    None with fewer than three maps; a comparison is within map error when the gap in mean hits
    (``fom_b``) is below floor share x the reference's mean hits.
    """
    base = ExperimentConfig.from_yaml(cfg.experiment)
    output = Path(cfg.output)
    holdout = Path(cfg.holdout)
    scoring = {"validate": {"resolutions": list(cfg.resolutions)}}
    specs = cfg.method_specs()
    method_cfgs: dict[str, ExperimentConfig] = {}
    note_methods: dict[str, list[str]] = {}
    problems: list[str] = []
    for spec in specs:
        try:
            mcfg = build_method_config(base, spec, holdout, cfg.runs, output).with_changes(scoring)
        except ValueError as e:
            problems.append(f"{spec.name}: {e}")
            continue
        method_cfgs[spec.name] = mcfg
        for lookup, name in ((registry.get_potential, mcfg.potential.method),
                             (registry.get_allocator, mcfg.allocation.method)):
            try:
                lookup(name)
            except ValueError as e:
                problems.append(f"{spec.name}: {e}")
        problems += [f"{spec.name}: {q}" for q in preflight_problems(mcfg)]
        try:
            for note in check_holdout(mcfg, holdout):
                note_methods.setdefault(note, []).append(spec.name)
        except ValueError as e:
            problems.append(f"{spec.name}: {e}")
    if problems:
        raise ValueError(f"{len(problems)} problem(s) in the benchmark's methods; no method was "
                         "run:\n" + "\n".join(f"  - {q}" for q in problems))
    previous = _previous_results(output)
    if previous and not overwrite:
        raise FileExistsError(f"{output} holds previous benchmark results "
                              f"({', '.join(str(p.parent.name) for p in previous)}); to replace "
                              "them pass overwrite=True")
    notes = [note if len(names) == len(specs) else f"{note} ({', '.join(names)})"
             for note, names in note_methods.items()]

    # The floor and the no-change scores read only input maps: computed now, so a bad map fails
    # before any run.
    floor_paths = [Path(p) for p in (cfg.floor_maps if cfg.floor_maps is not None
                                     else [base.calibration.t0, base.calibration.t1, holdout])]
    floor = None
    if len(floor_paths) >= 3:
        missing = [str(p) for p in floor_paths if not p.is_file()]
        if missing:
            raise ValueError(f"floor map(s) not found: {', '.join(missing)}")
        floor = reversion_from_paths(floor_paths, len(base.classes))
    else:
        notes.append(f"no map-error floor: {len(floor_paths)} floor map(s), three or more needed")
    null_cfg = build_method_config(base, MethodSpec(NO_CHANGE), holdout, cfg.runs,
                                   output).with_changes(scoring)
    null_scores = score_against_observed(null_cfg, null_cfg.allocation.start)
    null_agree = {f: null_scores[f"agree_r{f}"] for f in cfg.resolutions}

    runs = {name: Experiment(mcfg).run(overwrite=overwrite).runs
            for name, mcfg in method_cfgs.items()}
    stats = {name: method_stats(name, r) for name, r in runs.items()}
    null_res = {}
    for name, st in stats.items():
        model = {f: st.mean[f"agree_r{f}"] for f in cfg.resolutions if f"agree_r{f}" in st.mean}
        null_res[name] = null_resolution(model, null_agree)

    ref = cfg.reference
    comparisons = []
    for name in method_cfgs:
        if name == ref:
            continue
        c = compare_methods(_values(runs[name], "fom"), _values(runs[ref], "fom"), cfg.seed,
                            "fom", method=name, reference=ref)
        c.within_map_error = _within_map_error(stats[name], stats[ref], floor)
        comparisons.append(c)
    return BenchmarkResult(output, cfg, runs, null_scores, stats, comparisons, null_res, floor,
                           notes)


def _values(runs: list[RunOutcome], metric: str) -> np.ndarray:
    return np.array([r.metrics[metric] for r in runs
                     if r.status == "done" and metric in r.metrics], dtype=np.float64)


def _within_map_error(st: MethodStats, ref: MethodStats,
                      floor: ReversionResult | None) -> bool | None:
    if floor is None or not np.isfinite(floor.share):
        return None
    if "fom_b" not in st.mean or "fom_b" not in ref.mean:
        return None
    return bool(abs(st.mean["fom_b"] - ref.mean["fom_b"]) < floor.share * ref.mean["fom_b"])
