"""CARSparameters.tmp writer used only by tests (the package reads these files but never writes them)."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from landuse_projector.allocate.cars import CARSParams


def write_lines_crlf(path: str | Path, lines: Iterable[str]) -> Path:
    """Write UTF-8 lines with CRLF endings."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        for line in lines:
            f.write(line + "\r\n")
    return p


def _num(x: float) -> str:
    x = float(x)
    return str(int(x)) if x == int(x) else repr(x)


def _join(values: Iterable[float]) -> str:
    return ",".join(_num(v) for v in values)


def write_cars_tmp(path: str | Path, *, start_path, potential_paths: Sequence, out_path,
                   constraint_path, params: CARSParams, threads: int | None = None) -> Path:
    """Write a CARS parameter file."""
    n = len(potential_paths)
    lines = ["<Input classes>", str(n), "<Input LULC>", str(start_path), "<Input Probability Folder>"]
    lines += [str(q) for q in potential_paths]
    lines += ["<Output simulation>", str(out_path), "<Input Policy>",
              "" if constraint_path is None else str(constraint_path),
              "<Input Neighborhood>", _num(params.neighborhood),
              "<How many years>", str(len(params.demand)),
              "<Input thread count>", _num(params.threads if threads is None else threads),
              "<Patch generation>", _num(params.patch_decay),
              "<Expansion coefficient>", _num(params.expansion_coef),
              "<Neighborhood Weight>", _join(params.neighborhood_weights),
              "<Transition matrix>"]
    lines += [_join(row) for row in params.transition_matrix]
    lines.append("<Years and corresponding demands>")
    lines += [f"{i},{_join(int(d) for d in row)}" for i, row in enumerate(params.demand, 1)]
    zone = params.dev_type > 0
    lines += ["<Percentage of seeds>", _num(params.seed_fraction),
              "<Development type exist>", "1" if zone else "0",
              "<Development type>", str(int(params.dev_type)) if zone else "",
              "<Development weight>", _num(params.dev_weight)]
    return write_lines_crlf(path, lines)
