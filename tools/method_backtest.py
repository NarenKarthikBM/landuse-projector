"""Back-test methods on rolling windows of a yearly land-use series: writes backtest.csv.

For each start year y: calibrate on y -> y+h, simulate y+h -> y+2h from the y+h map, and score on
the y+2h map, whose class counts are the demand. Every method runs the same seeds and the same
demand stages. ``methods`` is a YAML mapping of method name to config changes, as in
``lup benchmark`` (``{}`` = the base experiment). Each method's ``allocation.start`` is set to the
window's start map, so a method that switches allocation method needs no ``start`` of its own.

Usage: ``python -m tools.method_backtest <experiment.yaml> <pattern with {year}> --methods M.yaml
--first 2000 --last 2010 --out DIR [--horizon 5] [--runs 10] [--stages auto]``.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Any

import yaml

from landuse_projector import Experiment, ExperimentConfig

FIELDS = ["window", "method", "runs", "met_demand", "fom_mean", "fom_sd", "kappa_mean",
          "sim_change_pct", "obs_change_pct", "hits", "false_alarms"]


def window_changes(changes: dict[str, Any], maps: dict[str, Path], stages, runs: int,
                   out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The method's changes with the window's start map, then the window's own settings."""
    method = {k: (dict(v) if isinstance(v, dict) else v) for k, v in changes.items()}
    method.setdefault("allocation", {})["start"] = str(maps["t1"])
    window = {
        "calibration": {"t0": str(maps["t0"]), "t1": str(maps["t1"]), "periods": None},
        "allocation": {"start": str(maps["t1"])},
        "demand": {"method": "from_map", "map": str(maps["target"]), "stages": stages},
        "validate": {"observed": str(maps["target"])},
        "runs": runs, "output": str(out),
    }
    return method, window


def summarise(window: str, name: str, runs) -> dict[str, Any]:
    done = [r for r in runs if r.status == "done"]
    if not done:
        return {"window": window, "method": name, "runs": 0, "met_demand": 0}

    def mean(k: str) -> float:
        return statistics.mean(r.metrics[k] for r in done)

    return {"window": window, "method": name, "runs": len(done),
            "met_demand": sum(r.stop_reason == "deviation_zero" for r in done),
            "fom_mean": mean("fom"),
            "fom_sd": statistics.stdev(r.metrics["fom"] for r in done) if len(done) > 1 else 0.0,
            "kappa_mean": mean("kappa"), "sim_change_pct": mean("simulated_change_pct"),
            "obs_change_pct": mean("observed_change_pct"), "hits": mean("fom_b"),
            "false_alarms": mean("fom_d")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("experiment", type=Path)
    p.add_argument("pattern", help="land-use map path with {year}")
    p.add_argument("--methods", type=Path, required=True, help="YAML: method name -> changes")
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--stages", choices=["none", "auto"], default="auto")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    base = ExperimentConfig.from_yaml(a.experiment)
    methods = yaml.safe_load(a.methods.read_text(encoding="utf-8")) or {}
    if not isinstance(methods, dict) or not methods:
        raise SystemExit(f"{a.methods}: expected a mapping of method name -> changes")
    stages = None if a.stages == "none" else "auto"
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for y in range(a.first, a.last + 1):
        maps = {k: Path(a.pattern.format(year=y + i * a.horizon)).resolve()
                for i, k in enumerate(("t0", "t1", "target"))}
        if not all(m.exists() for m in maps.values()):
            continue
        window = f"{y}-{y + a.horizon}-{y + 2 * a.horizon}"
        for name, changes in methods.items():
            method, settings = window_changes(changes or {}, maps, stages, a.runs,
                                              out / window / name)
            cfg = base.with_changes(method).with_changes(settings)
            row = summarise(window, name, Experiment(cfg).run(overwrite=True).runs)
            rows.append(row)
            print(f"{window} {name}: met {row['met_demand']}/{row['runs']}, FoM "
                  f"{row.get('fom_mean', float('nan')):.4f}", flush=True)
            with open(out / "backtest.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
    if not rows:
        raise SystemExit("no window has all three maps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
