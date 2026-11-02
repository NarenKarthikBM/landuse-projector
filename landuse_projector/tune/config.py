"""Configuration of ``lup tune`` and the holdout guard.

``TuneConfig.from_yaml`` resolves relative paths against the YAML file's folder, loads the main
experiment, and refuses (one ``ValueError`` listing every problem) a holdout that tuning would read,
a search-space entry the experiment cannot take, or a trial experiment that reads the holdout.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from landuse_projector.benchmark import _same_file, check_holdout
from landuse_projector.config import ConfigPath, ExperimentConfig
from landuse_projector.tune.objective import TunePeriod, build_trial_config
from landuse_projector.tune.space import Param, default_space, to_overrides

__all__ = ["ParamSpec", "TunePeriodConfig", "TuneConfig"]


class ParamSpec(BaseModel):
    """YAML form of :class:`~landuse_projector.tune.space.Param`."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Dotted config path, e.g. 'allocation.decay'.")
    kind: Literal["float", "int", "choice"] = Field(description="Kind of setting.")
    low: float | None = Field(None, description="Lower bound (float, int).")
    high: float | None = Field(None, description="Upper bound (float, int).")
    log: bool = Field(False, description="Search in log space (needs low > 0).")
    choices: list[Any] | None = Field(None, description="Allowed values (choice).")
    index: int | None = Field(None, ge=0, description="Element of a list setting.")

    @model_validator(mode="after")
    def _check(self) -> ParamSpec:
        if self.kind == "choice":
            if not self.choices:
                raise ValueError(f"{self.path}: kind 'choice' needs a non-empty 'choices'")
        else:
            if self.low is None or self.high is None:
                raise ValueError(f"{self.path}: kind {self.kind!r} needs 'low' and 'high'")
            if self.low > self.high:
                raise ValueError(f"{self.path}: low {self.low} is above high {self.high}")
            if self.log and self.low <= 0:
                raise ValueError(f"{self.path}: log search needs low > 0")
        return self

    def to_param(self) -> Param:
        return Param(self.path, self.kind, self.low, self.high, self.log,
                     tuple(self.choices) if self.choices is not None else None, self.index)


class TunePeriodConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t0: ConfigPath = Field(description="Land-use map at the start of the tuning "
                                       "calibration period.")
    t1: ConfigPath = Field(description="Land-use map at its end; the simulation "
                                       "starts here.")
    target: ConfigPath = Field(description="Map the tuning runs are scored against "
                                           "and take their demand from; never the holdout.")


class TuneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment: ConfigPath = Field(description="Main experiment (e.g. 2010-2020); "
                                               "tuning never runs it.")
    period: TunePeriodConfig = Field(description="Earlier maps to tune on.")
    holdout: ConfigPath = Field(description="Map kept out of tuning, for the fair "
                                            "test afterwards.")
    repeats: int = Field(5, ge=1, le=100, description="Runs per trial.")
    n_random: int = Field(40, ge=1, description="Random trials.")
    n_local: int = Field(20, ge=0, description="Refinement trials.")
    top_k: int = Field(5, ge=1, description="Best trials the refinement perturbs.")
    shape_weight: float = Field(0.05, ge=0, description="Weight of the landscape "
                                                         "shape penalty in the score.")
    churn_weight: float = Field(0.01, ge=0, description="Weight of the churn "
                                "penalty: simulated change beyond the net change the demand needs, "
                                "as a multiple of that need (5 = six times the needed change).")
    tune_potential: bool = Field(False, description="Also tune the potential (LEAS/GBM n_trees "
                                                    "or ANN hidden, and sample_rate; default "
                                                    "space only).")
    space: list[ParamSpec] | None = Field(None, description="Search space; None = "
                                                            "the default space.")
    search: Literal["random", "optuna"] = Field("random", description="Search "
                                                                      "strategy.")
    seed: int = Field(0, ge=0, description="Seed of the search and the trial runs.")
    keep_maps: bool = Field(False, description="Keep each trial's run folders.")
    output: ConfigPath = Field(description="Output folder (trials.csv, best config).")

    def tune_period(self) -> TunePeriod:
        return TunePeriod(Path(self.period.t0), Path(self.period.t1), Path(self.period.target))

    def space_params(self, n_classes: int, base: ExperimentConfig | None = None) -> list[Param]:
        """The search space; the default one follows ``base``'s allocation and potential methods
        (CARS and LEAS when ``base`` is None)."""
        if self.space is None:
            if base is None:
                return default_space(n_classes, self.tune_potential)
            return default_space(n_classes, self.tune_potential, base.allocation.method,
                                 base.potential.method)
        return [s.to_param() for s in self.space]

    @classmethod
    def from_yaml(cls, path: str | Path) -> TuneConfig:
        """Load ``path``; relative paths resolve against the YAML file's folder. Raises one
        ``ValueError`` listing every problem with the holdout, the space and the experiment."""
        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a YAML mapping at the top level")
        cfg = cls.model_validate(data, context={"base_dir": path.absolute().parent})
        problems = cfg._problems()
        if problems:
            raise ValueError(f"{len(problems)} problem(s) in {path}:\n"
                             + "\n".join(f"  - {q}" for q in problems))
        return cfg

    def _problems(self) -> list[str]:
        problems: list[str] = []
        holdout = Path(self.holdout)
        for name in ("t0", "t1", "target"):
            if _same_file(Path(getattr(self.period, name)), holdout):
                problems.append(f"holdout {holdout} is also a tuning map (period.{name}); "
                                "tuning must not read the holdout")
        try:
            base = ExperimentConfig.from_yaml(self.experiment)
        except (OSError, ValueError) as e:
            problems.append(f"experiment {self.experiment}: {e}")
            return problems
        period = self.tune_period()
        try:
            trial = build_trial_config(base, period, {}, 1, 0, Path(self.output), 0)
            check_holdout(trial, holdout)
        except ValueError as e:
            problems.append(str(e))
        for p in self.space_params(len(base.classes), base):
            try:
                base.with_changes(to_overrides({p.key: _midpoint(p)}, base))
            except (ValueError, IndexError, AttributeError, TypeError, KeyError) as e:
                problems.append(f"space {p.key}: {_short(e)}")
        return problems


def _midpoint(p: Param) -> Any:
    if p.kind == "choice":
        return p.choices[0]
    mid = math.sqrt(p.low * p.high) if p.log else (p.low + p.high) / 2
    return int(round(mid)) if p.kind == "int" else float(mid)


def _short(e: Exception) -> str:
    if isinstance(e, IndexError):
        return "index is beyond the end of that list in the experiment"
    if isinstance(e, AttributeError):
        return "no such field in the experiment"
    return str(e).replace("\n", "; ")
