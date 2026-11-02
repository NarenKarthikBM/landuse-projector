"""File names and CSV writers for the package's own output layout.

Layout under the output folder::

    run.log, provenance.json, summary.csv
    shared/   maps/ (expansion, shared potentials), model/, drivers/
    run_NNN/  maps/ (potential_*, simulated_*), validation/ (metrics.csv, confusion.csv),
              model/ (driver_importance, training, pair_fits, transitions), snapshots/
"""
from __future__ import annotations

import csv
import logging
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

MAPS = "maps"
MODEL = "model"
VALIDATION = "validation"
SNAPSHOTS = "snapshots"
SHARED = "shared"
SHARED_DRIVERS = "drivers"
LOG = "run.log"
PROVENANCE = "provenance.json"
SUMMARY = "summary.csv"
LEGACY_RECORD = "run_record.json"
LEGACY_RUNS = "runs.csv"
PROGRESS_LOGGER = "landuse_projector.progress"

# LEAS and CARS progress lines: kept off the root handlers; run.log attaches its own handler.
logging.getLogger(PROGRESS_LOGGER).propagate = False

ClassNames = Mapping[int, str] | None

_BAND = re.compile(r"potential_(\d+)(_[a-z0-9_]+)?\.tif")
_PAIR = re.compile(r"_to_\d")


def slug(name: str | None) -> str:
    """Lowercase ASCII name with runs of other characters turned into `_`."""
    if not name:
        return ""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _label(k: int, names: ClassNames) -> str:
    s = slug(names.get(k)) if names else ""
    return f"{k}_{s}" if s else str(k)


def potential_name(k: int, names: ClassNames = None, baseline: bool = False) -> str:
    return f"potential_{'baseline_' if baseline else ''}{_label(k, names)}.tif"


def pair_name(i: int, j: int, names: ClassNames = None, baseline: bool = False) -> str:
    return f"potential_{'baseline_' if baseline else ''}{_label(i, names)}_to_{_label(j, names)}.tif"


def simulated_name(stage: int) -> str:
    return f"simulated_{stage}.tif"


def expansion_name(period: int | None = None) -> str:
    return "expansion.tif" if period is None else f"expansion_p{period}.tif"


def potential_bands(folder: Path) -> list[Path]:
    """Per-class potential files in a folder, sorted by class code."""
    sure: dict[int, list[Path]] = {}
    unsure: dict[int, list[Path]] = {}      # also readable as a pair file: potential_<i>_to_<j>...
    for p in Path(folder).iterdir():
        m = _BAND.fullmatch(p.name)
        if m:
            (unsure if _PAIR.search(p.name) else sure).setdefault(int(m.group(1)), []).append(p)
    found: list[tuple[int, Path]] = [(k, p) for k, ps in sure.items() for p in ps]
    if found:
        # a class named e.g. "Built up to 2020" is not a pair file when it is the only file for its code
        found += [(k, ps[0]) for k, ps in unsure.items() if k not in sure and len(ps) == 1]
    if not found:
        raise ValueError(f"no potential_<k>.tif files in {folder}")
    found.sort(key=lambda t: (t[0], t[1].name))
    codes = [k for k, _ in found]
    if len(set(codes)) != len(codes):
        raise ValueError(f"class codes repeat in the potential files in {folder}")
    if codes != list(range(1, len(codes) + 1)):
        raise ValueError(f"potential class codes must run 1 to {len(codes)} with no gap, got {codes}")
    return [p for _, p in found]


def expand_potential_args(paths: Sequence[Path]) -> list[Path]:
    """Replace each directory by its per-class potential files; keep files as given."""
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        out.extend(potential_bands(p) if p.is_dir() else [p])
    return out


def format_value(v: float | int) -> str:
    f = float(v)
    if f == f and f not in (float("inf"), float("-inf")) and f == int(f):
        return str(int(f))
    return repr(f)


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    return format_value(v)


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow([_cell(v) for v in row])
    return path


def _name(names: ClassNames, k: int) -> str:
    return (names or {}).get(k, "")


def write_driver_importance(path: Path, contributions: np.ndarray, drivers: Sequence[str],
                            names: ClassNames) -> Path:
    rows = [[k, _name(names, k), *row] for k, row in enumerate(np.asarray(contributions), 1)]
    return write_csv(path, ["class", "name", *drivers], rows)


def write_training(path: Path, positives, negatives, rmse, oob_rmse, names: ClassNames) -> Path:
    rows = [[k, _name(names, k), *vals]
            for k, vals in enumerate(zip(positives, negatives, rmse, oob_rmse, strict=True), 1)]
    return write_csv(path, ["class", "name", "positives", "negatives", "rmse", "oob_rmse"], rows)


def write_ann_training(path: Path, res, names: ClassNames) -> Path:
    """One row per class (training cells), then the network's fit on the training sample."""
    rows = [[k, _name(names, k), int(v), "", "", "", ""] for k, v in enumerate(res.samples, 1)]
    rows.append(["all", "", int(np.sum(res.samples)), res.accuracy, res.rmse, res.iterations,
                 int(res.converged)])
    return write_csv(path, ["class", "name", "samples", "accuracy", "rmse", "iterations",
                            "converged"], rows)


def write_inertia(path: Path, inertia: Sequence[Sequence[float]], names: ClassNames) -> Path:
    """Each stage's final inertia per class."""
    rows = [[s, k, _name(names, k), v] for s, row in enumerate(inertia, 1)
            for k, v in enumerate(row, 1)]
    return write_csv(path, ["stage", "class", "name", "inertia"], rows)


_PAIR_COLUMNS = ["from_class", "to_class", "allowed", "positives", "negatives", "used", "fitted", "rmse"]


def write_pair_fits(path: Path, fits: Sequence[Mapping[str, object]]) -> Path:
    return write_csv(path, _PAIR_COLUMNS, ([f[c] for c in _PAIR_COLUMNS] for f in fits))


def write_transitions(path: Path, tallies: Sequence[np.ndarray], names: ClassNames) -> Path:
    rows = []
    for s, tally in enumerate(tallies, 1):
        t = np.asarray(tally)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                rows.append([s, i + 1, _name(names, i + 1), j + 1, _name(names, j + 1), t[i, j]])
    return write_csv(path, ["stage", "from_class", "from_name", "to_class", "to_name", "cells"], rows)


def write_metrics(path: Path, metrics: Mapping[str, float], merge: bool = False) -> Path:
    path = Path(path)
    rows: dict[str, str] = {}
    if merge and path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            next(fh, None)
            rows = {r[0]: r[1] for r in csv.reader(fh) if r}
    for k, v in metrics.items():
        rows[k] = format_value(v)
    return write_csv(path, ["metric", "value"], rows.items())


def write_confusion(path: Path, matrix: np.ndarray, names: ClassNames) -> Path:
    m = np.asarray(matrix)
    header = ["observed_class", "observed_name", *range(1, m.shape[1] + 1)]
    rows = [[k, _name(names, k), *row] for k, row in enumerate(m, 1)]
    return write_csv(path, header, rows)
