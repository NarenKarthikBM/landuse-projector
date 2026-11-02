"""Registry of potential and allocation methods.

A potential method is ``fn(cfg, ctx) -> list[Path] | list[list[Path]]``: it gets the whole
``ExperimentConfig`` and the ``RunContext`` and returns either one development-potential raster per
class, in class order (N band paths), or an N x N nested list for a pair stack, where ``[i][j]`` is
the potential of moving from class i+1 to class j+1. An allocation method is
``fn(cfg, ctx, bands, demand) -> Path``: ``bands`` is exactly what the potential method returned;
it returns the simulated map and may record ``"iterations"`` and ``"stop_reason"`` in ``ctx.stats``.
Methods write rasters under ``ctx.maps_dir`` and model tables under ``ctx.model_dir``.

Built-ins: potentials ``leas``, ``gbm``, ``ann`` and ``precomputed``; allocators ``cars`` and
``inertia``. Plugins come from the
entry-point groups ``landuse_projector.potential`` and ``landuse_projector.allocator`` (each entry
point loads to the method function; its name is the method name). Registering a name that exists
replaces it (last wins) and logs a warning.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING

from landuse_projector import outputs
from landuse_projector.allocate.cars import run_cars
from landuse_projector.allocate.inertia import run_inertia_ca
from landuse_projector.config import (
    ANNConfig,
    CARSConfig,
    InertiaCAConfig,
    LEASConfig,
    PrecomputedPotentialConfig,
)
from landuse_projector.memory import recheck_cars
from landuse_projector.potential.ann import run_ann
from landuse_projector.potential.drivers import list_drivers
from landuse_projector.potential.leas import run_leas
from landuse_projector.potential.neighbourhood import prepare_neighbourhood_drivers
from landuse_projector.potential.pairs import run_pair_potentials

if TYPE_CHECKING:
    from landuse_projector.config import ExperimentConfig
    from landuse_projector.pipeline import RunContext

__all__ = ["get_allocator", "get_potential", "register_allocator", "register_potential"]

log = logging.getLogger(__name__)

POTENTIAL_GROUP = "landuse_projector.potential"
ALLOCATOR_GROUP = "landuse_projector.allocator"

_POTENTIALS: dict[str, Callable] = {}
_ALLOCATORS: dict[str, Callable] = {}
_loaded = False


# ---------------------------------------------------------------- built-ins

def leas_potential(cfg: ExperimentConfig, ctx: RunContext) -> list[Path] | list[list[Path]]:
    """LEAS on the expansion map (or on calibration t1 when ``input: lulc``).

    With ``calibration.periods`` it trains on every period's expansion map at once
    (``ctx.expansion_maps``, each with its weight; see ``run_leas``).

    It returns the ``potential_<k>_<class>`` rasters (with ``future_drivers``, the ones predicted
    from them; the calibration ones are kept as ``potential_baseline_*``). With ``per_transition``
    it returns the N x N ``potential_<i>_<class>_to_<j>_<class>`` stack instead, fitted on
    calibration t0 -> t1 (``input`` is not used). Model tables go to ``ctx.model_dir``:
    ``driver_importance.csv`` and ``training.csv``, or ``pair_fits.csv`` with ``per_transition``.
    """
    pot = cfg.potential
    if not isinstance(pot, LEASConfig):
        raise TypeError(f"potential method 'leas' needs a LEAS config, got {type(pot).__name__}")
    drivers, future = pot.drivers, dict(pot.future_drivers)
    if pot.neighbourhood_drivers is not None:
        drivers, predict_map = prepare_neighbourhood_drivers(
            pot.drivers, cfg.calibration.t0, cfg.allocation.start,
            pot.neighbourhood_drivers.radii_m, len(cfg.classes), ctx.shared_dir / outputs.SHARED_DRIVERS)
        future = {**future, **predict_map}  # Predict on the start map's shares
    params = pot.to_params(seed=ctx.seed_potential, n_drivers=len(list_drivers(drivers)))
    if ctx.memory is not None:
        params.threads = ctx.memory.threads("leas", params.threads)
    if pot.per_transition:
        pairs = run_pair_potentials(cfg.calibration.t0, cfg.calibration.t1, drivers,
                                    ctx.maps_dir, params, cfg.allocation.transition_matrix,
                                    future or None, class_names=cfg.classes)
        outputs.write_pair_fits(ctx.model_dir / "pair_fits.csv", pairs.fits)
        return pairs.paths
    if pot.input == "lulc":
        train_map = cfg.calibration.t1
    elif ctx.expansion_maps is not None:
        train_map = ctx.expansion_maps
    elif ctx.expansion_map is not None:
        train_map = ctx.expansion_map
    else:
        raise ValueError("LEAS input 'expansion' needs the expansion map, which was not made")
    res = run_leas(train_map, drivers, ctx.maps_dir, params, future=future or None,
                   class_names=cfg.classes, large=ctx.large("leas"))
    outputs.write_driver_importance(ctx.model_dir / "driver_importance.csv", res.contributions,
                                    res.drivers, cfg.classes)
    outputs.write_training(ctx.model_dir / "training.csv", res.positives, res.negatives, res.rmse,
                           res.oob_rmse, cfg.classes)
    # With planned drivers CARS simulates on the future bands (policy scenario workflow).
    return list(res.allocated_paths)


def precomputed_potential(cfg: ExperimentConfig, ctx: RunContext) -> list[Path]:
    """The potential rasters named in the config, unchanged."""
    pot = cfg.potential
    if not isinstance(pot, PrecomputedPotentialConfig):
        raise TypeError(f"potential method 'precomputed' needs bands, got {type(pot).__name__}")
    return list(pot.bands)


def ann_potential(cfg: ExperimentConfig, ctx: RunContext) -> list[Path]:
    """Neural-network probability of occurrence, trained on ``potential.train_map``; writes the
    ``potential_<k>_<class>`` bands and ``model/ann_training.csv``."""
    pot = cfg.potential
    if not isinstance(pot, ANNConfig):
        raise TypeError(f"potential method 'ann' needs an ANN config, got {type(pot).__name__}")
    train = {"start": cfg.allocation.start, "t0": cfg.calibration.t0,
             "t1": cfg.calibration.t1}[pot.train_map]
    res = run_ann(train, pot.drivers, ctx.maps_dir, pot.to_params(ctx.seed_potential),
                  len(cfg.classes), class_names=cfg.classes)
    ctx.model_dir.mkdir(parents=True, exist_ok=True)
    outputs.write_ann_training(ctx.model_dir / "ann_training.csv", res, cfg.classes)
    return list(res.band_paths)


def _iteration_callbacks(cfg: ExperimentConfig, ctx: RunContext):
    """(on_iteration or None, snapshot writer or None) from ``ctx`` and ``cfg.snapshots``."""
    snap = cfg.snapshots
    writer = None
    callbacks = [ctx.on_iteration] if ctx.on_iteration is not None else []
    if snap.every is not None:
        from landuse_projector.viz import SnapshotWriter
        writer = SnapshotWriter(ctx.run_dir / outputs.SNAPSHOTS, cfg.classes, snap.every, snap.gif)
        callbacks.append(writer)

    def on_iteration(state) -> None:
        for cb in callbacks:
            cb(state)

    return (on_iteration if callbacks else None), writer


def _record_stages(cfg: ExperimentConfig, ctx: RunContext, stages) -> None:
    outputs.write_transitions(ctx.model_dir / "transitions.csv", [s.tally for s in stages],
                              cfg.classes)
    ctx.stats["iterations"] = sum(s.iterations for s in stages)
    # A staged run met demand only if every stage did: report the first stage that did not.
    ctx.stats["stop_reason"] = next((s.stop_reason for s in stages
                                     if s.stop_reason != "deviation_zero"),
                                    stages[-1].stop_reason)


def inertia_allocator(cfg: ExperimentConfig, ctx: RunContext, bands: list[Path],
                      demand: list[list[int]]) -> Path:
    """Self-adaptive inertia and roulette competition from ``allocation.start``; writes
    ``maps/simulated_<stage>.tif``, ``model/transitions.csv`` and ``model/inertia.csv``."""
    alloc = cfg.allocation
    if not isinstance(alloc, InertiaCAConfig):
        raise TypeError(f"allocation method 'inertia' needs an inertia config, got "
                        f"{type(alloc).__name__}")
    on_iteration, writer = _iteration_callbacks(cfg, ctx)
    res = run_inertia_ca(alloc.start, bands, ctx.maps_dir,
                         alloc.to_params(demand=demand, seed=ctx.seed_allocation),
                         constraint_path=alloc.restrict, on_iteration=on_iteration)
    if writer is not None:
        writer.finish()
    ctx.model_dir.mkdir(parents=True, exist_ok=True)
    _record_stages(cfg, ctx, res.stages)
    outputs.write_inertia(ctx.model_dir / "inertia.csv", res.inertia, cfg.classes)
    return res.stages[-1].path


def cars_allocator(cfg: ExperimentConfig, ctx: RunContext, bands: list[Path] | list[list[Path]],
                   demand: list[list[int]]) -> Path:
    """CARS from ``allocation.start``; writes ``maps/simulated_<stage>.tif`` and
    ``model/transitions.csv`` (every stage's tally)."""
    alloc = cfg.allocation
    if not isinstance(alloc, CARSConfig):
        raise TypeError(f"allocation method 'cars' needs a CARS config, got {type(alloc).__name__}")
    params = alloc.to_params(demand=demand, seed=ctx.seed_allocation)
    on_iteration, writer = _iteration_callbacks(cfg, ctx)
    large = ctx.large("cars")
    if ctx.memory is not None and not large:
        large = recheck_cars(ctx.memory, cfg, bands)
    scratch = None
    if large and ctx.memory is not None and ctx.memory.scratch is not None:
        scratch = ctx.memory.scratch / f"cars_{ctx.run_dir.name}"
    res = run_cars(alloc.start, bands, ctx.maps_dir, params,
                   constraint_path=alloc.restrict, on_iteration=on_iteration,
                   large=large, scratch=scratch)
    if scratch is not None:
        try:
            scratch.parent.rmdir()       # the scratch folder, once no run uses it
        except OSError:
            pass
    if writer is not None:
        writer.finish()
    _record_stages(cfg, ctx, res.stages)
    return res.stages[-1].path


# ---------------------------------------------------------------- registry

def _put(table: dict[str, Callable], kind: str, name: str, fn: Callable) -> None:
    if not callable(fn):
        raise TypeError(f"{kind} {name!r}: expected a callable, got {type(fn).__name__}")
    if name in table and table[name] is not fn:
        log.warning("%s method %r is replaced by %r", kind, name, getattr(fn, "__qualname__", fn))
    table[name] = fn


def _load_group(group: str, table: dict[str, Callable], kind: str) -> None:
    for ep in entry_points(group=group):
        try:
            fn = ep.load()
        except Exception as e:  # a broken plugin must not break the package
            log.warning("cannot load %s plugin %r (%s): %s: %s", kind, ep.name, ep.value,
                        type(e).__name__, e)
            continue
        _put(table, kind, ep.name, fn)


def _ensure_loaded() -> None:
    """Fill the tables once: built-ins first, then entry-point plugins."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    _POTENTIALS.update(leas=leas_potential, precomputed=precomputed_potential,
                       gbm=leas_potential, ann=ann_potential)
    _ALLOCATORS.update(cars=cars_allocator, inertia=inertia_allocator)
    _load_group(POTENTIAL_GROUP, _POTENTIALS, "potential")
    _load_group(ALLOCATOR_GROUP, _ALLOCATORS, "allocator")


def register_potential(name: str, fn: Callable) -> None:
    """Register ``fn(cfg, ctx) -> list[Path]`` as potential method ``name`` (replaces an existing one)."""
    _ensure_loaded()
    _put(_POTENTIALS, "potential", name, fn)


def register_allocator(name: str, fn: Callable) -> None:
    """Register ``fn(cfg, ctx, bands, demand) -> Path`` as allocation method ``name``."""
    _ensure_loaded()
    _put(_ALLOCATORS, "allocator", name, fn)


def _get(table: dict[str, Callable], kind: str, group: str, name: str) -> Callable:
    _ensure_loaded()
    try:
        return table[name]
    except KeyError:
        raise ValueError(f"unknown {kind} method {name!r}; registered: {sorted(table)} (plugins "
                         f"register with register_{kind}() or the {group!r} entry-point group)") from None


def get_potential(name: str) -> Callable:
    return _get(_POTENTIALS, "potential", POTENTIAL_GROUP, name)


def get_allocator(name: str) -> Callable:
    return _get(_ALLOCATORS, "allocator", ALLOCATOR_GROUP, name)
