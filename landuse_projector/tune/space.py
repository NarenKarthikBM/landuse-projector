"""The search space of ``lup tune``: parameters, sampling, local perturbation, config overrides.

A point is a flat ``{key: value}`` dict. ``key`` is the dotted config path, with ``[i]`` when the
parameter is one element of a list (``allocation.neighbor_weights[0]`` is class 1's weight).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from landuse_projector.config import ExperimentConfig

PERTURB_SD = 0.10          # Gaussian sd as a fraction of the (log) range
CHOICE_MOVE_PROB = 0.5     # chance that a choice moves to a neighbouring entry


@dataclass(frozen=True)
class Param:
    """One tunable setting. ``index`` addresses one element of a list-valued setting."""

    path: str
    kind: Literal["float", "int", "choice"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: tuple | None = None
    index: int | None = None

    @property
    def key(self) -> str:
        return self.path if self.index is None else f"{self.path}[{self.index}]"


def default_space(n_classes: int, tune_potential: bool, allocation: str = "cars",
                  potential: str = "leas") -> list[Param]:
    """The default search space for the allocation method; potential parameters (LEAS/GBM or ANN)
    only when ``tune_potential``."""
    if allocation == "inertia":
        space = [Param("allocation.neighborhood", "choice", choices=(3, 5, 7))]
    else:
        space = [
            Param("allocation.decay", "float", 0.1, 1.0),
            Param("allocation.expansion_coef", "float", 0.01, 1.0, log=True),
            Param("allocation.seed_fraction", "float", 1e-5, 1e-3, log=True),
            Param("allocation.neighborhood", "choice", choices=(3, 5, 7)),
        ]
    space += [Param("allocation.neighbor_weights", "float", 0.0, 1.0, index=k)
              for k in range(n_classes)]
    if tune_potential and potential == "ann":
        space += [Param("potential.hidden", "int", 4, 32),
                  Param("potential.sample_rate", "float", 0.005, 0.05, log=True)]
    elif tune_potential:
        space += [Param("potential.n_trees", "int", 10, 100),
                  Param("potential.sample_rate", "float", 0.005, 0.05, log=True)]
    return space


def sample(space: list[Param], rng: np.random.Generator) -> dict[str, Any]:
    """A random point: floats uniform (log-uniform when ``log``), ints and choices uniform."""
    point: dict[str, Any] = {}
    for p in space:
        if p.kind == "choice":
            point[p.key] = p.choices[int(rng.integers(len(p.choices)))]
        elif p.kind == "int":
            point[p.key] = int(rng.integers(int(p.low), int(p.high) + 1))
        elif p.log:
            point[p.key] = float(math.exp(rng.uniform(math.log(p.low), math.log(p.high))))
        else:
            point[p.key] = float(rng.uniform(p.low, p.high))
    return point


def perturb(space: list[Param], point: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """A nearby point: floats and ints move by Gaussian noise (sd 10 % of the range, in log space
    for log parameters), clipped to the bounds, ints rounded; a choice moves to a random neighbour
    in its list with probability 0.5."""
    new: dict[str, Any] = {}
    for p in space:
        v = point[p.key]
        if p.kind == "choice":
            i = p.choices.index(v)
            if rng.random() < CHOICE_MOVE_PROB:
                options = [j for j in (i - 1, i + 1) if 0 <= j < len(p.choices)]
                i = options[int(rng.integers(len(options)))]
            new[p.key] = p.choices[i]
            continue
        lo, hi = (math.log(p.low), math.log(p.high)) if p.log else (p.low, p.high)
        x = math.log(v) if p.log else float(v)
        x = min(max(x + rng.normal(0.0, PERTURB_SD * (hi - lo)), lo), hi)
        x = math.exp(x) if p.log else x
        if p.kind == "int":
            new[p.key] = min(max(int(round(x)), int(p.low)), int(p.high))
        else:
            new[p.key] = float(min(max(x, p.low), p.high))
    return new


def to_overrides(point: dict[str, Any], base: ExperimentConfig) -> dict[str, Any]:
    """A nested YAML-shaped dict for ``ExperimentConfig.with_changes``.

    Indexed entries are written into a copy of ``base``'s list (lists replace whole).
    """
    out: dict[str, Any] = {}
    lists: dict[str, list] = {}
    for key, value in point.items():
        path, _, idx = key.partition("[")
        parts = path.split(".")
        node = out
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        if idx:
            if path not in lists:
                cur: Any = base
                for part in parts:
                    cur = getattr(cur, part)
                lists[path] = [float(v) for v in cur]
                node[parts[-1]] = lists[path]
            lists[path][int(idx.rstrip("]"))] = value
        else:
            node[parts[-1]] = value
    return out
