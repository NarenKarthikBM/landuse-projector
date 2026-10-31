"""One run's scorecard: FoM at several resolutions, census Kappa, transitions and patch shapes.

Keys of :func:`score_run`:

- ``fom``, ``fom_a`` .. ``fom_d``, ``producers``, ``users``: FoM at the map's own resolution
  (equal to :func:`fom_arrays`);
- ``fom_class<k>``, ``observed_change_pct``, ``simulated_change_pct``: per-class FoM of the gains
  into class ``k`` and the % of valid cells changed from the initial map (see
  :func:`change_metrics`);
- ``fom_r<f>`` and ``agree_r<f>`` for every resolution ``f`` (blocks of ``f x f`` cells);
  at ``f == 1`` they are ``fom`` and ``oa`` (the block functions run only for f > 1);
- ``kappa``, ``oa``: census Kappa and overall accuracy of the simulation against the truth;
- ``transition_<i>_<j>``: cells going from class ``i`` (initial map) to ``j`` (simulation);
- ``class<k>_<metric>``: landscape metrics of the simulation (patch_count, mean_patch_area,
  largest_patch_index, edge_density).

Every value is a float.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from landuse_projector.evaluate.fom import change_counts, change_metrics, fom_arrays
from landuse_projector.evaluate.kappa import kappa_arrays
from landuse_projector.evaluate.landscape import landscape_metrics
from landuse_projector.evaluate.multires import multires_agreement, multires_fom
from landuse_projector.evaluate.transitions import transition_counts

__all__ = ["null_resolution", "score_run"]


def score_run(initial, truth, sim, n: int, nodata: float | None, cell_area: float,
              resolutions: Sequence[int] = (1, 3, 10)) -> dict[str, float]:
    """Score ``sim`` against ``truth`` (both started from ``initial``); classes are 1..``n``."""
    initial, truth, sim = (np.asarray(a) for a in (initial, truth, sim))
    m: dict[str, float] = {}
    f = fom_arrays(initial, truth, sim, nodata, n)     # resolution 1: no block arrays needed
    m.update(fom=f.fom, fom_a=f.a, fom_b=f.b, fom_c=f.c, fom_d=f.d,
             producers=f.producers, users=f.users)
    m.update(change_metrics(change_counts(initial, truth, sim, nodata, n)))
    for r in dict.fromkeys(resolutions):
        m[f"fom_r{r}"] = f.fom if r == 1 else multires_fom(initial, truth, sim, n, r, nodata).fom
    k = kappa_arrays(sim, truth, nodata, n, sampling="census")
    m.update(kappa=k.kappa, oa=k.oa)
    for r in dict.fromkeys(resolutions):
        m[f"agree_r{r}"] = k.oa if r == 1 else multires_agreement(sim, truth, n, r, nodata)
    tm = transition_counts(initial, sim, n)
    for i in range(n):
        for j in range(n):
            m[f"transition_{i + 1}_{j + 1}"] = tm[i, j]
    for c, metrics in landscape_metrics(sim, range(1, n + 1), cell_area).items():
        for name, v in metrics.items():
            m[f"class{c}_{name}"] = v
    return {key: float(v) for key, v in m.items()}


def null_resolution(model: Mapping[int, float], null: Mapping[int, float]) -> int | None:
    """Smallest resolution (in both maps) where the model's agreement beats the null's; else None."""
    for r in sorted(set(model) & set(null)):
        if model[r] > null[r]:
            return r
    return None
