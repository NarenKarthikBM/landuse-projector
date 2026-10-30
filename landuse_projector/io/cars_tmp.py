"""Reading CARSparameters.tmp settings files (the package never writes them)."""
from __future__ import annotations

import re
from pathlib import Path

from landuse_projector.allocate.cars import CARSParams

_TAGS = (
    "Input classes", "Input LULC", "Input Probability Folder", "Output simulation", "Input Policy",
    "Input Neighborhood", "How many years", "Input thread count", "Patch generation",
    "Expansion coefficient", "Neighborhood Weight", "Transition matrix",
    "Years and corresponding demands", "Percentage of seeds", "Development type exist",
    "Development type", "Development weight",
)
_IGNORED = ("Iteration of freedom", "Input patch size")
_FLOAT = re.compile(r"[ \t]*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_INT = re.compile(r"[ \t]*[+-]?\d+")


def _atof(s: str) -> float:
    m = _FLOAT.match(s)
    return float(m.group().strip()) if m else 0.0


def _atoi(s: str) -> int:
    m = _INT.match(s)
    return int(m.group().strip()) if m else 0


def _fields(s: str) -> list[str]:
    return [f.strip() for f in s.split(",") if f.strip()]


def _decode(raw: bytes) -> tuple[str, str]:
    for enc, name in (("utf-8", "utf-8"), ("gbk", "gbk")):
        try:
            return raw.decode(enc).lstrip("﻿"), name
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1"), "latin-1"


def read_cars_tmp(path: str | Path) -> tuple[CARSParams, dict]:
    """Read a CARS parameter file."""
    text, encoding = _decode(Path(path).read_bytes())
    warnings: list[str] = []
    blocks: dict[str, list[str]] = {}
    cur: list[str] | None = None
    for raw in text.split("\n"):
        line = raw.rstrip("\r")
        s = line.strip()
        if s.startswith("<") and s.endswith(">"):
            tag = s[1:-1]
            if tag in _IGNORED:
                warnings.append(f"<{tag}> is ignored")
            elif tag not in _TAGS:
                warnings.append(f"unknown tag <{tag}>")
            elif tag in blocks:
                warnings.append(f"repeated tag <{tag}>: the last one is used")
            cur = blocks[tag] = []
        elif cur is not None:
            cur.append(line)
    for tag in _TAGS:
        if tag not in blocks:
            raise ValueError(f"missing tag <{tag}>")

    def vals(tag: str) -> list[str]:
        v = [x.strip() for x in blocks[tag]]
        while v and not v[-1]:
            v.pop()
        return v

    def one(tag: str) -> str:
        v = vals(tag)
        return v[0] if v else ""

    n = _atoi(one("Input classes"))
    y = _atoi(one("How many years"))
    potentials = vals("Input Probability Folder")
    if len(potentials) != n:
        raise ValueError(f"<Input Probability Folder> has {len(potentials)} lines, expected {n}")
    weights = [_atof(f) for f in _fields(one("Neighborhood Weight"))]
    if len(weights) != n:
        raise ValueError(f"<Neighborhood Weight> has {len(weights)} values, expected {n}")
    rows = vals("Transition matrix")
    if len(rows) != n:
        raise ValueError(f"<Transition matrix> has {len(rows)} rows, expected {n}")
    matrix = [[_atof(f) for f in _fields(r)] for r in rows]
    if any(len(r) != n for r in matrix):
        raise ValueError(f"<Transition matrix> rows must have {n} values")
    drows = vals("Years and corresponding demands")
    if len(drows) != y:
        raise ValueError(f"<Years and corresponding demands> has {len(drows)} lines, expected {y}")
    labels, demand = [], []
    for r in drows:
        f = _fields(r)
        if len(f) != n + 1:
            raise ValueError(f"<Years and corresponding demands> lines need {n + 1} fields, got {len(f)}")
        labels.append(_atoi(f[0]))
        demand.append([int(_atof(v)) for v in f[1:]])

    threads = _atoi(one("Input thread count"))
    params = CARSParams(
        neighborhood=_atoi(one("Input Neighborhood")),
        patch_decay=_atof(one("Patch generation")),
        expansion_coef=_atof(one("Expansion coefficient")),
        seed_fraction=_atof(one("Percentage of seeds")),
        threads=threads,
        neighborhood_weights=weights,
        transition_matrix=matrix,
        demand=demand,
        dev_type=int(_atof(one("Development type"))),
        dev_weight=_atof(one("Development weight")),
    )
    policy = blocks["Input Policy"][0].strip() if blocks["Input Policy"] else ""
    info = {
        "start_path": Path(one("Input LULC")),
        "potential_paths": [Path(q) for q in potentials],
        "out_path": Path(one("Output simulation")),
        "constraint_path": Path(policy) if policy else None,
        "threads": threads,
        "year_labels": labels,
        "encoding": encoding,
        "warnings": warnings,
    }
    return params, info
