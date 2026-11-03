"""Experiment configuration: pydantic models that load from and save to YAML.

Field defaults are read from ``LEASParams`` / ``CARSParams`` so there is one source of truth. Each
field description gives the paper symbol where there is one.

Paths: ``ExperimentConfig.from_yaml`` resolves every relative path against the YAML file's folder.
A model built directly in Python keeps its paths as given (use absolute paths there).
``to_yaml`` writes paths under the target file's folder as relative paths and all others as
absolute paths; a relative path in a Python-built model is written unchanged and so becomes
relative to the YAML file when it is loaded again.

``potential.method`` names other than ``leas`` and ``precomputed`` load as
``PluginPotentialConfig``; the plugin registry checks the name when a run starts.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    PrivateAttr,
    Tag,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from landuse_projector import demand as demand_mod
from landuse_projector.allocate.cars import CARSParams
from landuse_projector.allocate.inertia import InertiaParams
from landuse_projector.potential.ann import ANNParams
from landuse_projector.potential.leas import LEASParams

__all__ = [
    "ANNConfig", "CalibrationConfig", "CARSConfig", "DemandFromMap", "DemandTable",
    "ExperimentConfig", "GBMConfig", "InertiaCAConfig", "LEASConfig", "PeriodConfig",
    "PluginPotentialConfig", "PrecomputedPotentialConfig", "SnapshotConfig", "ValidateConfig",
    "ZoneConfig",
]


def _default(cls: type, name: str) -> Any:
    """Default of field ``name`` of dataclass ``cls`` (the single source of truth)."""
    for f in dataclasses.fields(cls):
        if f.name == name:
            if f.default is dataclasses.MISSING:
                raise KeyError(f"{cls.__name__}.{name} has no default")
            return f.default
    raise KeyError(f"{cls.__name__} has no field {name!r}")


def _resolve(p: Path, info: ValidationInfo) -> Path:
    base = (info.context or {}).get("base_dir")
    if base is None or p.is_absolute():
        return p
    return Path(base) / p


# A path that, when loaded through from_yaml, is resolved against the YAML file's folder.
ConfigPath = Annotated[Path, AfterValidator(_resolve)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- potential

class NeighbourhoodDriversConfig(_Model):
    radii_m: list[Annotated[float, Field(gt=0)]] = Field(
        min_length=1, description="Radii in metres; one share raster per class and radius.")


class LEASConfig(_Model):
    method: Literal["leas"] = Field(
        description="Development potential by LEAS (land expansion analysis strategy).")
    drivers: ConfigPath = Field(description="Folder of driver rasters.")
    input: Literal["expansion", "lulc"] = Field(
        "expansion",
        description="Map LEAS trains on: 'expansion' = land expansion map between t0 and t1 "
                    "(default); 'lulc' = the t1 land-use map (large-region mode).")
    expansion_unchanged: Literal["nodata", "background"] = Field(
        "nodata",
        description="Cells unchanged between t0 and t1 in the expansion map: 'nodata' (the README's "
                    "convert step, the default) or 'background' (kept as class 0).")
    n_trees: int = Field(_default(LEASParams, "n_trees"), ge=1,
                         description="Trees per class forest.")
    sample_rate: float = Field(_default(LEASParams, "sample_rate"), gt=0.0, le=1.0,
                               description="Share of cells sampled.")
    mtry: int | None = Field(
        None, ge=1,
        description="Drivers tried per split (absolute count). None = number of drivers.")
    threads: int = Field(_default(LEASParams, "threads"), ge=1,
                         description="Thread count. Speed only; output is identical.")
    high_precision: bool = Field(_default(LEASParams, "high_precision"),
                                 description="Float64 potentials, nodata -9999.")
    future_drivers: dict[str, ConfigPath] = Field(
        default_factory=dict,
        description="Planned (future) drivers: driver file name -> replacement "
                    "raster; adds devprob_Update_* bands.")
    rescale: Literal["none", "rank", "quantile"] = Field(
        "none",
        description="Put every class's potential on one scale after prediction: 'rank' = "
                    "share of cells with a lower or equal potential; 'quantile' = quantile "
                    "normalisation to the classes' mean distribution; 'none' = unchanged (default).")
    neighbourhood_drivers: NeighbourhoodDriversConfig | None = Field(
        None,
        description="Adds, per class and radius, the share of that class within the "
                    "radius as a driver: from calibration t0 when fitting, from allocation.start "
                    "when predicting.")
    per_transition: bool = Field(
        False,
        description="Fit one model per allowed from→to pair (transition_matrix 1s) on "
                    "cells that start in the from-class at calibration t0; CARS then uses each "
                    "cell's own from-class potentials.")

    def to_params(self, seed: int, n_drivers: int) -> LEASParams:
        """LEAS run parameters; ``mtry=None`` becomes ``n_drivers``."""
        return LEASParams(
            n_trees=self.n_trees,
            mtry=self.mtry if self.mtry is not None else n_drivers,
            sample_rate=self.sample_rate,
            threads=self.threads,
            high_precision=self.high_precision,
            seed=seed,
        )


class GBMConfig(LEASConfig):
    """LEAS with gradient boosting in place of the random forest; every LEAS option applies."""

    method: Literal["gbm"] = Field(  # type: ignore[assignment]
        description="Development potential by gradient boosting, one model per class.")
    n_trees: int = Field(100, ge=1, description="Boosting iterations "
                                                "(HistGradientBoostingClassifier max_iter).")
    learning_rate: float = Field(_default(LEASParams, "learning_rate"), gt=0,
                                 description="Boosting learning rate.")
    max_leaf_nodes: int = Field(_default(LEASParams, "max_leaf_nodes"), ge=2,
                                description="Largest number of leaves per boosted tree.")

    def to_params(self, seed: int, n_drivers: int) -> LEASParams:
        p = super().to_params(seed, n_drivers)
        p.model, p.learning_rate, p.max_leaf_nodes = "gbm", self.learning_rate, self.max_leaf_nodes
        return p


class PrecomputedPotentialConfig(_Model):
    method: Literal["precomputed"] = Field(description="Use existing development-potential rasters.")
    bands: list[ConfigPath] = Field(
        description="One potential raster per class, in class order.")
    rescale: Literal["none", "rank", "quantile"] = Field(
        "none",
        description="Put every class's potential on one scale after prediction: 'rank' = "
                    "share of cells with a lower or equal potential; 'quantile' = quantile "
                    "normalisation to the classes' mean distribution; 'none' = unchanged (default).")


class ANNConfig(_Model):
    """Probability of occurrence of every class from one neural network (see
    ``landuse_projector.potential.ann``)."""

    method: Literal["ann"] = Field(
        description="Probability of occurrence from a neural network (one hidden layer, softmax "
                    "output).")
    drivers: ConfigPath = Field(description="Folder of driver rasters.")
    train_map: Literal["start", "t0", "t1"] = Field(
        "start",
        description="Land-use map the network learns from: 'start' = allocation.start (default), "
                    "'t0' / 't1' = calibration t0 / t1.")
    hidden: int = Field(_default(ANNParams, "hidden"), ge=1, description="Hidden-layer units.")
    sample_rate: float = Field(_default(ANNParams, "sample_rate"), gt=0.0, le=1.0,
                               description="Share of the valid cells used for training.")
    sampling: Literal["random", "uniform"] = Field(
        _default(ANNParams, "sampling"),
        description="'random' = cells at random (class shares follow the map); 'uniform' = the "
                    "same number of cells from every class.")
    decay: float = Field(_default(ANNParams, "decay"), ge=0.0,
                         description="L2 weight decay of the network.")
    max_iter: int = Field(_default(ANNParams, "max_iter"), ge=1,
                          description="Most L-BFGS iterations.")
    rescale: Literal["none", "rank", "quantile"] = Field(
        "none",
        description="Put every class's potential on one scale after prediction: 'rank' = "
                    "share of cells with a lower or equal potential; 'quantile' = quantile "
                    "normalisation to the classes' mean distribution; 'none' = unchanged (default).")

    def to_params(self, seed: int) -> ANNParams:
        return ANNParams(hidden=self.hidden, sample_rate=self.sample_rate, sampling=self.sampling,
                         decay=self.decay, max_iter=self.max_iter, seed=seed)


class PluginPotentialConfig(_Model):
    """A potential method from a registered plugin. In YAML the options sit next to ``method``."""

    method: str = Field(description="Name of a registered potential plugin.")
    options: dict[str, Any] = Field(default_factory=dict,
                                    description="Plugin options (the other keys of the YAML mapping).")

    @model_validator(mode="before")
    @classmethod
    def _collect_options(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        rest = {k: v for k, v in data.items() if k != "method"}
        if set(rest) <= {"options"} and isinstance(rest.get("options", {}), dict):
            return data   # already in model form (method, options)
        out: dict[str, Any] = {"options": rest}
        if "method" in data:
            out["method"] = data["method"]
        return out

    @model_serializer(mode="plain")
    def _flat(self) -> dict[str, Any]:
        return {"method": self.method, **self.options}


_BUILTIN_POTENTIALS = ("leas", "precomputed", "gbm", "ann")


def _potential_tag(v: Any) -> str:
    method = v.get("method") if isinstance(v, dict) else getattr(v, "method", None)
    return method if method in _BUILTIN_POTENTIALS else "plugin"


PotentialConfig = Annotated[
    Annotated[LEASConfig, Tag("leas")]
    | Annotated[PrecomputedPotentialConfig, Tag("precomputed")]
    | Annotated[GBMConfig, Tag("gbm")]
    | Annotated[ANNConfig, Tag("ann")]
    | Annotated[PluginPotentialConfig, Tag("plugin")],
    Discriminator(_potential_tag),
]


# ---------------------------------------------------------------- demand

class DemandStage(_Model):
    reach: list[int] = Field(description="Classes that reach their final target in this stage "
                                         "(classes reached earlier stay there).")
    buffer: int = Field(ge=1, description="Class that takes up the difference so the stage keeps "
                                          "the start total; every other class keeps its start count.")


_STAGES_DESCRIPTION = (
    "Intermediate stages before the final one, which always has every class at its target; each "
    "stage is one CARS stage. None (default) = one stage. Example: [{reach: [2, 3, 4], buffer: 1}]. "
    "'auto' picks the plan from the demand and the calibration transitions "
    "(landuse_projector.demand.auto_stages); the plan is written to provenance.json.")


class DemandFromMap(_Model):
    method: Literal["from_map"] = Field(description="Demand = class counts of a target map.")
    map: ConfigPath = Field(description="Target land-use map (e.g. the observed end-year map).")
    stages: list[DemandStage] | Literal["auto"] | None = Field(None, description=_STAGES_DESCRIPTION)


class DemandTable(_Model):
    method: Literal["table"] = Field(description="Demand given as a table.")
    counts: dict[int, int] = Field(
        description="Class code -> target cell count; "
                    "keys must be exactly 1..N.")
    stages: list[DemandStage] | Literal["auto"] | None = Field(None, description=_STAGES_DESCRIPTION)


DemandConfig = Annotated[DemandFromMap | DemandTable, Field(discriminator="method")]


# ---------------------------------------------------------------- allocation

class ZoneConfig(_Model):
    class_code: int = Field(ge=1, description="Class developed inside the "
                                              "planning zone (restriction value 2).")
    weight: float = Field(description="Zone weight w.")


class CARSConfig(_Model):
    method: Literal["cars"] = Field(description="Allocation by CARS (patch-generating cellular automaton).")
    start: ConfigPath = Field(description="Land-use map the simulation starts from.")
    restrict: ConfigPath | None = Field(
        None, description="Restriction map (0 = frozen, 1 = convertible, 2 = zone).")
    neighborhood: int = Field(_default(CARSParams, "neighborhood"),
                              description="Window size (odd; an even size "
                                          "becomes the next odd one).")
    decay: float = Field(_default(CARSParams, "patch_decay"),
                         description="Paper δ: decay factor of the threshold θ.")
    expansion_coef: float = Field(_default(CARSParams, "expansion_coef"),
                                  description="Paper μ (seed branch).")
    seed_fraction: float = Field(_default(CARSParams, "seed_fraction"),
                                 description="Cap on seed activations as a "
                                             "fraction of all cells.")
    neighbor_weights: list[float] = Field(
        description="Paper w_k: one weight per class.")
    transition_matrix: list[list[int]] = Field(
        description="N x N of 0/1, row = from class, column = to class.")
    threads: int = Field(_default(CARSParams, "threads"), ge=1,
                         description="Thread count. Recorded only on the in-memory path; on the "
                                     "large-raster path 1 visits tiles on one thread and more run "
                                     "tiles in parallel (propose, then accept).")
    zone: ZoneConfig | None = Field(None, description="Planning development zone; None = off.")
    direction_rule: Literal["first_iteration", "always"] = Field(
        "first_iteration",
        description="When a cell may only convert from a class that must shrink to one that must "
                    "grow (signs of the stage-start gaps). 'first_iteration' (default): first "
                    "iteration only, after which a class below its target can still lose cells "
                    "to one above it. 'always' applies the rule in every iteration of every "
                    "stage.")
    met_class_rule: Literal["freeze", "trade"] = Field(
        "freeze",
        description="What a class that has reached its target may do. 'freeze' (default): it "
                    "neither gains nor loses cells. 'trade': it may still give a cell, but a "
                    "class at or below its target gives only to a class below its own target, "
                    "and is then refilled. 'trade' stops the stall where the only class with "
                    "cells to spare never borders the class that still needs them.")

    @field_validator("neighborhood")
    @classmethod
    def _check_neighborhood(cls, n: int) -> int:
        # An even size becomes the next odd one (CARSParams does that); 1, 0 and negative
        # sizes leave no neighbours, so they are refused here, when the YAML loads.
        if n < 2:
            raise ValueError(f"neighborhood must be 3 or more (an even size becomes the next odd "
                             f"one), got {n}")
        return n

    @field_validator("transition_matrix")
    @classmethod
    def _check_matrix(cls, m: list[list[int]]) -> list[list[int]]:
        return _check_transition_matrix(m)

    @model_validator(mode="after")
    def _check_sizes(self) -> CARSConfig:
        n = len(self.transition_matrix)
        if len(self.neighbor_weights) != n:
            raise ValueError(f"neighbor_weights has {len(self.neighbor_weights)} entries; "
                             f"transition_matrix has {n} classes")
        if self.zone is not None and self.zone.class_code > n:
            raise ValueError(f"zone.class_code {self.zone.class_code} is not a class (1..{n})")
        return self

    @classmethod
    def from_cars_tmp(cls, path: str | Path) -> tuple[CARSConfig, dict]:
        """Convert a ``CARSparameters.tmp`` settings file to a ``CARSConfig``.

        Returns the config and the ``read_cars_tmp`` info dict (``warnings``, ``potential_paths``,
        ...) with ``demand`` added: one row of class counts per stage. Paths stay as written in
        the file.
        """
        from landuse_projector.io.cars_tmp import read_cars_tmp

        p, info = read_cars_tmp(path)
        data: dict[str, Any] = {
            "method": "cars",
            "start": info["start_path"],
            "restrict": info["constraint_path"],
            "neighborhood": p.neighborhood,
            "decay": p.patch_decay,
            "expansion_coef": p.expansion_coef,
            "seed_fraction": p.seed_fraction,
            "neighbor_weights": [float(v) for v in p.neighborhood_weights],
            "transition_matrix": [[int(v) for v in row] for row in p.transition_matrix],
            "threads": info["threads"],
        }
        if p.dev_type > 0:
            data["zone"] = {"class_code": p.dev_type, "weight": p.dev_weight}
        return cls.model_validate(data), {**info, "demand": [list(r) for r in p.demand]}

    def to_params(self, demand: list[list[int]], seed: int) -> CARSParams:
        """CARS run parameters; ``demand`` holds one row of N counts per stage."""
        kw: dict[str, Any] = {}
        if self.zone is not None:
            kw = {"dev_type": self.zone.class_code, "dev_weight": self.zone.weight}
        if self.direction_rule == "always":
            kw["iterations_of_freedom"] = 2**31 - 1
        if self.met_class_rule == "trade":
            kw["trade"] = True
        return CARSParams(
            neighborhood=self.neighborhood,
            patch_decay=self.decay,
            expansion_coef=self.expansion_coef,
            seed_fraction=self.seed_fraction,
            threads=self.threads,
            neighborhood_weights=list(self.neighbor_weights),
            transition_matrix=[list(r) for r in self.transition_matrix],
            demand=[list(r) for r in demand],
            seed=seed,
            **kw,
        )


def _check_transition_matrix(m: list[list[int]]) -> list[list[int]]:
    n = len(m)
    if n == 0:
        raise ValueError("transition_matrix is empty")
    for i, row in enumerate(m):
        if len(row) != n:
            raise ValueError(f"transition_matrix must be {n} x {n}; row {i + 1} has {len(row)} "
                             "entries")
        bad = [v for v in row if v not in (0, 1)]
        if bad:
            raise ValueError(f"transition_matrix entries must be 0 or 1; row {i + 1} has {bad}")
    return m


class InertiaCAConfig(_Model):
    """Allocation by self-adaptive inertia and roulette competition (see
    ``landuse_projector.allocate.inertia``)."""

    method: Literal["inertia"] = Field(
        description="Allocation by a cellular automaton with self-adaptive inertia and roulette "
                    "competition.")
    start: ConfigPath = Field(description="Land-use map the simulation starts from.")
    restrict: ConfigPath | None = Field(
        None, description="Restriction map (0 = frozen, any other value = convertible).")
    neighborhood: int = Field(_default(InertiaParams, "neighborhood"),
                              description="Window size N (odd, 3 or more); N x N - 1 neighbours.")
    neighbor_weights: list[float] = Field(description="Neighbourhood weight w_k per class (0..1).")
    transition_matrix: list[list[int]] = Field(
        description="N x N of 0/1, row = from class, column = to class.")
    conversion_cost: list[list[float]] | None = Field(
        None,
        description="N x N conversion cost sc in [0, 1] (row = from, column = to); the roulette "
                    "weight is multiplied by 1 - sc. None = 0 everywhere.")
    max_iterations: int = Field(_default(InertiaParams, "max_iterations"), ge=1,
                                description="Most iterations per demand stage.")
    guard: Literal["reached", "start", "direction"] = Field(
        _default(InertiaParams, "guard"),
        description="How demand is held. 'reached' (default): a class that meets its demand is "
                    "frozen, otherwise cells compete freely. 'start': also, no class moves further "
                    "from its demand than at the stage start. 'direction': a class gains only "
                    "while below demand and loses only while above it.")
    threads: int = Field(1, ge=1, description="Not used (the sweep runs on one thread); kept so "
                                              "configs can switch allocation methods.")

    @field_validator("neighborhood")
    @classmethod
    def _check_neighborhood(cls, n: int) -> int:
        if n < 3 or n % 2 == 0:
            raise ValueError(f"neighborhood must be an odd size of 3 or more, got {n}")
        return n

    @field_validator("transition_matrix")
    @classmethod
    def _check_matrix(cls, m: list[list[int]]) -> list[list[int]]:
        return _check_transition_matrix(m)

    @model_validator(mode="after")
    def _check_sizes(self) -> InertiaCAConfig:
        n = len(self.transition_matrix)
        if len(self.neighbor_weights) != n:
            raise ValueError(f"neighbor_weights has {len(self.neighbor_weights)} entries; "
                             f"transition_matrix has {n} classes")
        if self.conversion_cost is not None:
            c = self.conversion_cost
            if len(c) != n or any(len(r) != n for r in c):
                raise ValueError(f"conversion_cost must be {n} x {n}")
            if any(not 0.0 <= v <= 1.0 for r in c for v in r):
                raise ValueError("conversion_cost entries must be in [0, 1]")
        return self

    def to_params(self, demand: list[list[int]], seed: int) -> InertiaParams:
        return InertiaParams(
            neighborhood=self.neighborhood,
            neighborhood_weights=list(self.neighbor_weights),
            transition_matrix=[list(r) for r in self.transition_matrix],
            conversion_cost=None if self.conversion_cost is None
            else [list(r) for r in self.conversion_cost],
            demand=[list(r) for r in demand],
            max_iterations=self.max_iterations,
            guard=self.guard,
            seed=seed,
        )


AllocationConfig = Annotated[CARSConfig | InertiaCAConfig, Field(discriminator="method")]


# ---------------------------------------------------------------- experiment

class PeriodConfig(_Model):
    t0: ConfigPath = Field(description="Land-use map at the start of this calibration period.")
    t1: ConfigPath = Field(description="Land-use map at the end of this calibration period.")
    weight: float = Field(1.0, gt=0,
                          description="Sampling weight: this period's change is sampled "
                                      "at sample_rate × weight / max weight.")


class CalibrationConfig(_Model):
    t0: ConfigPath = Field(description="Land-use map at the start of the calibration period.")
    t1: ConfigPath = Field(description="Land-use map at the end of the calibration period.")
    periods: list[PeriodConfig] | None = Field(
        None, min_length=1,
        description="Several calibration periods pooled for training (expansion input "
                    "only); each period's change is sampled at sample_rate × weight / max weight. "
                    "t0/t1 stay the main period used by other steps.")


class ValidateConfig(_Model):
    observed: ConfigPath | None = Field(
        None, description="Observed map to score the simulation against (Kappa, FoM); None = skip.")
    kappa_sampling: Literal["census", "sampled"] = Field(
        "census", description="'census' = every cell; 'sampled' = Kappa on a random sample of cells.")
    kappa_rate: float = Field(1.0, gt=0.0, le=1.0, description="Share of cells sampled ('sampled' only).")
    resolutions: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: [1], min_length=1,
        description="Block sizes in cells for multi-resolution FoM and agreement "
                    "(summary.csv columns fom_r<f>, agree_r<f>); 1 = the map's own cells.")


class SnapshotConfig(_Model):
    every: int | None = Field(None, ge=1, description="Iterations between PNG snapshots; None = off.")
    gif: bool = Field(True, description="Join the snapshots into a GIF.")


class MemoryConfig(_Model):
    budget_gb: float | None = Field(
        None, gt=0,
        description="Memory budget in GB; None = 80% of the available RAM. A stage whose estimated "
                    "peak exceeds it runs its large-raster path (see landuse_projector.memory).")
    scratch: ConfigPath | None = Field(
        None, description="Folder for the large-raster CARS scratch files; None = <output>/scratch.")
    mode: Literal["auto", "normal", "large"] = Field(
        "auto", description="'auto' picks each stage's path from the budget; 'normal' and 'large' "
                            "force every stage (for testing or to override the estimates).")


class ExperimentConfig(_Model):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    classes: dict[int, str] = Field(description="Class code -> name; codes must be 1..N.")
    calibration: CalibrationConfig
    potential: PotentialConfig
    demand: DemandConfig
    allocation: AllocationConfig
    # Named validate_ in Python because BaseModel.validate exists; the YAML key is "validate".
    validate_: ValidateConfig = Field(default_factory=ValidateConfig, alias="validate")
    snapshots: SnapshotConfig = Field(default_factory=SnapshotConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    seed: int = Field(0, ge=0, description="Base seed; each run's seeds are spawned from it.")
    runs: int = Field(1, ge=1, description="Number of runs (replicates).")
    replicate_potential: bool = Field(
        True, description="Re-fit the potential in every run with that run's seed (False = fit once).")
    output: ConfigPath = Field(description="Output folder.")
    # Folder of the YAML file this config was loaded from; None when built in Python.
    _config_dir: Path | None = PrivateAttr(None)

    @property
    def config_dir(self) -> Path | None:
        """Folder of the YAML file (set by ``from_yaml``), for plugins resolving relative options."""
        return self._config_dir

    def __eq__(self, other: object) -> bool:
        # Equal settings are equal configs, whichever folder they were loaded from.
        if not isinstance(other, BaseModel):
            return NotImplemented
        return type(self) is type(other) and self.__dict__ == other.__dict__

    @field_validator("classes")
    @classmethod
    def _check_classes(cls, classes: dict[int, str]) -> dict[int, str]:
        n = len(classes)
        missing = sorted(set(range(1, n + 1)) - set(classes))
        if n == 0 or missing:
            raise ValueError(f"classes must be numbered 1..N without gaps; missing {missing}, "
                             f"got {sorted(classes)}")
        return dict(sorted(classes.items()))

    @model_validator(mode="after")
    def _check_consistency(self) -> ExperimentConfig:
        n = len(self.classes)
        m = len(self.allocation.transition_matrix)
        if m != n:
            raise ValueError(f"allocation.transition_matrix has {m} classes; classes has {n}")
        if isinstance(self.potential, PrecomputedPotentialConfig) and len(self.potential.bands) != n:
            raise ValueError(f"potential.bands has {len(self.potential.bands)} rasters; classes has {n}")
        if isinstance(self.demand, DemandTable):
            demand_mod.from_table(self.demand.counts, n)
        if self.calibration.periods is not None:
            self._check_periods()
        return self

    def _check_periods(self) -> None:
        """``calibration.periods`` pools expansion maps for LEAS/GBM; refuse what it cannot feed."""
        pot = self.potential
        what = None
        if not isinstance(pot, LEASConfig):
            what = f"potential.method {pot.method!r} (only leas and gbm train on the periods)"
        elif pot.input == "lulc":
            what = "potential.input 'lulc'"
        elif pot.per_transition:
            what = "potential.per_transition"
        elif pot.neighbourhood_drivers is not None:
            what = "potential.neighbourhood_drivers"
        if what is not None:
            raise ValueError(f"{what} is not supported with calibration.periods yet (it uses the "
                             "single calibration t0/t1)")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Load ``path``; relative paths resolve against the YAML file's folder."""
        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a YAML mapping at the top level")
        cfg = cls.model_validate(data, context={"base_dir": path.absolute().parent})
        cfg._config_dir = path.absolute().parent
        return cfg

    def with_changes(self, changes: dict[str, Any]) -> ExperimentConfig:
        """A validated copy with ``changes`` (YAML-shaped, e.g. ``{"allocation": {"decay": 0.9}}``).

        ``changes`` is deep-merged into this config's YAML form: nested mappings merge, lists
        replace, and a mapping whose ``method`` changes replaces that section wholesale (so no
        fields of the old method are left over). The result is validated again; relative paths in
        ``changes`` resolve against ``config_dir`` when it is set, and ``config_dir`` is kept.
        """
        data = _merge(self.model_dump(mode="python", by_alias=True), changes)
        base = self._config_dir
        cfg = type(self).model_validate(data, context={"base_dir": base} if base else None)
        cfg._config_dir = base
        return cfg

    def to_yaml(self, path: str | Path) -> Path:
        """Write the config to ``path``; paths under its folder are written relative to it."""
        path = Path(path)
        base = path.absolute().parent
        data = _relativize(self.model_dump(mode="python", by_alias=True), base)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return path


def _merge(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in changes.items():
        old = out.get(k)
        if (isinstance(v, dict) and isinstance(old, dict)
                and ("method" not in v or v["method"] == old.get("method"))):
            out[k] = _merge(old, v)
        else:
            out[k] = v
    return out


def _relativize(v: Any, base: Path) -> Any:
    if isinstance(v, Path):
        if v.is_absolute() and v.is_relative_to(base):
            return v.relative_to(base).as_posix()
        return v.as_posix() if not v.is_absolute() else str(v)
    if isinstance(v, dict):
        return {k: _relativize(x, base) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_relativize(x, base) for x in v]
    return v
