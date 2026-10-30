"""Per-class cell-count demand for CARS, from a target map or an explicit table."""
from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import rasterio
import yaml

from landuse_projector.io.raster import is_nodata, read_rows, row_strips, strip_rows


def from_map(path: str | Path, n_classes: int) -> list[int]:
    """Counts of codes 1..n_classes in the map at ``path``; nodata cells are excluded."""
    bad: set = set()
    counts = np.zeros(n_classes + 1, np.int64)
    with rasterio.open(path) as ds:        # row strips: the same counts without a full map
        for r0, r1 in row_strips(ds.height, strip_rows(ds.width)):
            data = read_rows(ds, r0, r1)
            valid = data[~is_nodata(data, ds.nodata)]
            out = (valid < 1) | (valid > n_classes)
            bad.update(np.unique(valid[out]).tolist())
            if not bad:
                counts += np.bincount(valid.astype(np.int64), minlength=n_classes + 1)[:n_classes + 1]
    if bad:
        raise ValueError(
            f"{Path(path).name}: codes outside 1..{n_classes} (and not nodata): "
            f"{sorted(bad)}")
    return [int(c) for c in counts[1:n_classes + 1]]


def from_table(counts: Mapping[int, int], n_classes: int) -> list[int]:
    """Demand from ``{class: cells}``; keys must be exactly 1..n_classes, values integers >= 0."""
    expected = set(range(1, n_classes + 1))
    keys = set(counts)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected, key=str)
        raise ValueError(f"demand table keys must be exactly 1..{n_classes}; "
                         f"missing {missing}, unexpected {extra}")
    out = []
    for k in range(1, n_classes + 1):
        v = counts[k]
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
            raise ValueError(f"demand for class {k} must be an integer >= 0, got {v!r}")
        out.append(int(v))
    return out


def from_file(path: str | Path, n_classes: int) -> list[int]:
    """Demand from a file: a target map (``.tif``), a ``class,count`` CSV, or a YAML mapping.

    The CSV needs a header with ``class`` and ``count`` columns; the YAML is ``{class: count}``.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        return from_map(path, n_classes)
    if suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in ("class", "count") if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{path}: demand CSV needs a 'class,count' header; missing "
                                 f"{missing}, got {reader.fieldnames}")
            counts = {int(r["class"]): int(r["count"]) for r in reader}
    elif suffix in (".yaml", ".yml"):
        counts = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(counts, dict):
            raise ValueError(f"{path}: expected a mapping of class -> count")
    else:
        raise ValueError(f"{path}: demand must be .tif, .csv or .yaml")
    return from_table(counts, n_classes)


def staged_rows(start: list[int], target: list[int],
                stages: list | None) -> list[list[int]]:
    """Demand rows for a staged run (one CARS stage per row); the last row is ``target``.

    Each entry of ``stages`` is a mapping (or object) with ``reach`` and ``buffer``. In that stage
    the ``reach`` classes, and every class reached in an earlier stage, go to their target; the
    ``buffer`` class takes up the difference so the row keeps the start total; every other class
    keeps its start count. A two-stage example is ``[{reach: [2, 3, 4], buffer: 1}]``: forest,
    grassland and water first, cropland as buffer, built-up held until the final stage.
    """
    n = len(start)
    rows: list[list[int]] = []
    reached: set[int] = set()
    for i, stage in enumerate(stages or [], 1):
        reach = list(stage["reach"] if isinstance(stage, Mapping) else stage.reach)
        buffer = int(stage["buffer"] if isinstance(stage, Mapping) else stage.buffer)
        if not reach:
            raise ValueError(f"demand stage {i}: reach must list at least one class")
        for k in [*reach, buffer]:
            if not 1 <= k <= n:
                raise ValueError(f"demand stage {i}: class {k} is not in 1..{n}")
        reached |= set(reach)
        if buffer in reached:
            raise ValueError(f"demand stage {i}: buffer class {buffer} is also reached "
                             f"(in this or an earlier stage)")
        row = [target[k - 1] if k in reached else start[k - 1] for k in range(1, n + 1)]
        row[buffer - 1] = sum(start) - (sum(row) - row[buffer - 1])
        if row[buffer - 1] < 0:
            raise ValueError(f"demand stage {i}: buffer class {buffer} would need a negative "
                             f"count ({row[buffer - 1]})")
        rows.append(row)
    rows.append(list(target))
    return rows


def auto_stages(start: list[int], target: list[int], calib: np.ndarray,
                transition_matrix: list[list[int]]) -> tuple[list[dict], str]:
    """Pick a stage plan from the demand and the calibration period; returns (stages, why).

    For each class that must grow, its main source in ``calib`` (calibration transition counts,
    row = from, column = to) and that source's share of its gains are found. The class is
    *blocked* when the source shrinks by less than half of what it usually supplies
    (``share x gain``): in one CARS stage a class that does not shrink gives few cells, so the
    gain would come from the wrong class. Then one intermediate stage is added: every
    other class reaches its target, the source is the buffer (it refills), the blocked classes
    are held; the final stage moves the source into them. With several blocked sources only the
    one with the largest unmet need is staged. ``[]`` (one stage) when nothing is blocked, the
    buffer would not refill, or ``transition_matrix`` forbids the routes.
    """
    n = len(start)
    s = np.asarray(start, np.int64)
    gap = np.asarray(target, np.int64) - s
    calib = np.asarray(calib, np.int64)
    tm = np.asarray(transition_matrix)
    blocked: dict[int, list[int]] = {}
    unmet: dict[int, float] = {}
    for w in np.nonzero(gap > 0)[0]:
        col = calib[:, w].copy()
        col[w] = 0
        if col.sum() == 0:
            continue
        m = int(col.argmax())
        need = col[m] / col.sum() * gap[w]
        supply = max(0, -int(gap[m]))
        if supply < 0.5 * need:
            blocked.setdefault(m, []).append(int(w))
            unmet[m] = unmet.get(m, 0.0) + need - supply
    if not blocked:
        return [], "one stage: every growing class's main calibration source shrinks enough"
    m = max(unmet, key=unmet.get)
    held = blocked[m]
    names = ", ".join(str(w + 1) for w in held)
    reach = [k for k in range(n) if k != m and k not in held]
    stage1_buffer = int(s.sum() - sum(int(target[k]) for k in reach)
                        - sum(int(s[k]) for k in held))
    if stage1_buffer <= s[m]:
        return [], (f"one stage: class(es) {names} grow mainly from class {m + 1}, but class "
                    f"{m + 1} would not refill in a first stage")
    if not any(gap[k] < 0 and tm[k, m] for k in reach) or not all(tm[m, w] for w in held):
        return [], (f"one stage: class(es) {names} grow mainly from class {m + 1}, but the "
                    f"transition matrix blocks the two-stage routes")
    why = (f"two stages: class(es) {names} grow mainly from class {m + 1} in calibration, but "
           f"class {m + 1} changes by {int(gap[m]):+d}; first the other classes reach their "
           f"targets with class {m + 1} as buffer, then class {m + 1} -> {names}")
    return [{"reach": [k + 1 for k in reach], "buffer": m + 1}], why
