"""Benchmark report: ``runs.csv``, ``summary.json``, ``REPORT.md`` and two charts.

:func:`write_report` turns a :class:`~landuse_projector.benchmark.BenchmarkResult` into files in
``result.output``. The charts need matplotlib (the ``viz`` extra), imported only when drawn.
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from landuse_projector.benchmark import NO_CHANGE, BenchmarkResult, MethodStats
from landuse_projector.config import ExperimentConfig
from landuse_projector.evaluate.landscape import landscape_metrics
from landuse_projector.io.raster import read_raster
from landuse_projector.pipeline import _versions

__all__ = ["write_report"]

NO_FLOOR = "not available (needs three or more dated maps)"
NEED_VIZ = "Charts need the viz extra: pip install 'landuse-projector[viz]'."
SHAPE_METRICS = ("patch_count", "mean_patch_area", "largest_patch_index", "edge_density")
HOW_TO_READ = [
    "FoM (figure of merit) is the share of all cells that changed, in the observed map or the "
    "simulation or both, that the simulation changed correctly; 0 means no correct change and "
    "1 means every change matched.",
    "A method is called better than the reference only when the 95 % bootstrap interval of the "
    "difference in mean FoM excludes 0 and the difference is larger than the reference's own "
    "run-to-run standard deviation; worse is the mirror image; anything else is no detectable "
    "difference.",
    "The Mann-Whitney p-value is shown for information only and does not enter the verdict. The "
    "verdict uses only the reference method's run-to-run standard deviation, so it depends on "
    "which method is the reference. A side with fewer than two completed runs, or with a FoM that "
    "is not a number, gives 'insufficient runs'.",
    "The null resolution is the smallest block size, in cells, at which a method's agreement with "
    "the observed map beats a map where nothing changed; 'never' means it does not, so the "
    "method is no better than predicting no change at any scale tested; 'n/a' means the method "
    "has no completed run.",
    "The map-error floor is the share of land-use changes that reverse within the dated input "
    "maps; changes that flip back that often may be map error rather than real change, so a "
    "difference between methods smaller than that share of the hits is marked within map error.",
]


def _clean(x: Any) -> Any:
    """JSON-safe copy: numpy scalars to Python, NaN and infinity to None, Paths to strings."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, Path):
        return str(x)
    return x


def _cell(v: float | None, nd: int = 4) -> str:
    return "n/a" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"


def _write_runs_csv(res: BenchmarkResult, path: Path) -> Path:
    keys = list(dict.fromkeys(k for runs in res.runs.values() for r in runs for k in r.metrics))
    keys += [k for k in res.null_scores if k not in keys]
    head = ["method", "run", "seed", "status", "error", "stop_reason", *keys]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(head)
        for name, runs in res.runs.items():
            for r in runs:
                w.writerow([name, r.index, r.seed, r.status, r.error or "", r.stop_reason or "",
                            *(r.metrics.get(k, "") for k in keys)])
        w.writerow([NO_CHANGE, "", "", "done", "", "", *(res.null_scores.get(k, "") for k in keys)])
    return path


def _write_summary(res: BenchmarkResult, path: Path) -> Path:
    data = {
        "config": res.config.model_dump(mode="json"),
        "notes": res.notes,
        "null_scores": res.null_scores,
        "methods": {n: dataclasses.asdict(s) for n, s in res.stats.items()},
        "comparisons": [dataclasses.asdict(c) for c in res.comparisons],
        "null_resolution": res.null_resolution,
        "floor": dataclasses.asdict(res.floor) if res.floor is not None else None,
        "versions": _versions(),
    }
    path.write_text(json.dumps(_clean(data), indent=2), encoding="utf-8")
    return path


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return out + ["| " + " | ".join(r) + " |" for r in rows]


def _mean_sd(st: MethodStats, k: str, nd: int = 4) -> str:
    return f"{_cell(st.mean.get(k), nd)} ± {_cell(st.sd.get(k), nd)}"


def _results(res: BenchmarkResult) -> list[str]:
    rs = list(res.config.resolutions)
    head = (["Method", "done", "failed", "FoM mean ± sd", "FoM 95 % CI", "A", "B", "C", "D"]
            + [f"FoM r{r}" for r in rs] + [f"agree r{r}" for r in rs] + ["null resolution", "potential s"])
    rows = []
    for n, st in res.stats.items():
        lo, hi = st.ci95.get("fom", (float("nan"),) * 2)
        nr = res.null_resolution.get(n)
        rows.append([n, str(st.n_done), str(st.n_failed), _mean_sd(st, "fom"),
                     f"{_cell(lo)} to {_cell(hi)}"]
                    + [_cell(st.mean.get(f"fom_{x}"), 1) for x in "abcd"]
                    + [_cell(st.mean.get(f"fom_r{r}")) for r in rs]
                    + [_cell(st.mean.get(f"agree_r{r}")) for r in rs]
                    + ["n/a" if st.n_done == 0 else "never" if nr is None else str(nr),
                     _cell(st.mean.get("potential_seconds"), 1)])
    ns = res.null_scores
    rows.append([NO_CHANGE, "1", "0", _cell(ns.get("fom")), "",
                 *(_cell(ns.get(f"fom_{x}"), 1) for x in "abcd"),
                 *(_cell(ns.get(f"fom_r{r}")) for r in rs),
                 *(_cell(ns.get(f"agree_r{r}")) for r in rs), "", ""])
    return _table(head, rows)


def _comparisons(res: BenchmarkResult) -> list[str]:
    if not res.comparisons:
        return ["Only one method: nothing to compare."]
    out = []
    for c in res.comparisons:
        line = (f"- {c.method} vs {c.reference} on {c.metric}: difference {c.diff:+.4f}, 95 % CI "
                f"{_cell(c.ci95[0])} to {_cell(c.ci95[1])}, reference sd {_cell(c.ref_sd)}, "
                f"Mann-Whitney p {_cell(c.p_mannwhitney)}: **{c.verdict}**{res.run_counts(c)}")
        if c.within_map_error:
            line += " (within map error)"
        out.append(line)
    return out


def _holdout_shapes(res: BenchmarkResult) -> dict[int, dict]:
    base = ExperimentConfig.from_yaml(res.config.experiment)
    ho = read_raster(res.config.holdout)
    t = ho.grid.transform
    return landscape_metrics(ho.data, list(base.classes), abs(t.a * t.e))


def _shapes(res: BenchmarkResult) -> list[str]:
    base = ExperimentConfig.from_yaml(res.config.experiment)
    holdout = _holdout_shapes(res)
    head = ["Class", "Metric", *res.stats, "holdout map"]
    rows = []
    for c, cname in base.classes.items():
        for m in SHAPE_METRICS:
            rows.append([f"{c} {cname}", m,
                         *(_cell(st.mean.get(f"class{c}_{m}"), 2) for st in res.stats.values()),
                         _cell(float(holdout[c][m]), 2)])
    return _table(head, rows)


def _floor(res: BenchmarkResult) -> list[str]:
    f = res.floor
    if f is None:
        return [NO_FLOOR]
    base = ExperimentConfig.from_yaml(res.config.experiment)
    rows = [[f"{k} {base.classes.get(k, '')}".strip(), str(int(v["gained"])), str(int(v["reverted"])),
             _cell(float(v["share"]))] for k, v in f.per_class.items()]
    return (_table(["Class", "gained", "reverted", "share reverted"], rows)
            + ["", f"Overall: {f.reverted} of {f.changed} changes reverted, share s = {_cell(f.share)}."])


def _report_md(res: BenchmarkResult, charts: list[Path], charts_note: str | None) -> str:
    cfg = res.config
    s = ["# Benchmark report", "", "## Setup", "",
         f"- Base experiment: {os.path.normpath(cfg.experiment)}",
         f"- Holdout map: {os.path.normpath(cfg.holdout)}",
         f"- Runs per method: {cfg.runs}", f"- Resolutions (cells): {cfg.resolutions}",
         f"- Reference method: {cfg.reference}", f"- Bootstrap seed: {cfg.seed}",
         f"- Methods: {', '.join(cfg.methods)}"]
    s += [f"- Note: {n}" for n in res.notes]
    s += ["", "## Results", "", *_results(res)]
    if charts:
        s += [""] + [f"![{p.stem}]({p.name})" for p in charts]
    if charts_note:
        s += ["", charts_note]
    s += ["", "## Comparisons", "", *_comparisons(res), "", "## Shapes", "", *_shapes(res),
          "", "## Map-error floor", "", *_floor(res), "", "## How to read this", "",
          *(f"- {p}" for p in HOW_TO_READ), ""]
    return "\n".join(s)


def _write_charts(res: BenchmarkResult, folder: Path) -> list[Path]:
    from matplotlib.figure import Figure  # ImportError when the viz extra is missing

    names = list(res.stats)
    fig = Figure(figsize=(1.6 * len(names) + 2.5, 4.5), dpi=100)
    ax = fig.subplots()
    data = [[r.metrics["fom"] for r in res.runs[n] if r.status == "done" and "fom" in r.metrics]
            for n in names]
    ax.boxplot([d if d else [float("nan")] for d in data])
    ax.set_xticks(range(1, len(names) + 1), names)
    nc = res.null_scores.get("fom")
    if nc is not None:
        ax.axhline(nc, linestyle="--", color="0.3", label=f"{NO_CHANGE} ({nc:.3f})")
        ax.legend(frameon=False)
    ax.set_ylabel("Figure of merit")
    ax.set_title("FoM per run")
    p1 = folder / "fom_by_method.png"
    fig.savefig(p1, format="png", bbox_inches="tight", facecolor="white")

    rs = list(res.config.resolutions)
    fig = Figure(figsize=(6, 4.5), dpi=100)
    ax = fig.subplots()
    for n, st in res.stats.items():
        ax.plot(rs, [st.mean.get(f"agree_r{r}", float("nan")) for r in rs], marker="o", label=n)
    ax.plot(rs, [res.null_scores.get(f"agree_r{r}", float("nan")) for r in rs], marker="s",
            linestyle="--", color="0.3", label=NO_CHANGE)
    ax.set_xlabel("Resolution (cells per block side)")
    ax.set_ylabel("Mean agreement")
    ax.set_title("Agreement by resolution")
    ax.legend(frameon=False)
    p2 = folder / "agreement_by_resolution.png"
    fig.savefig(p2, format="png", bbox_inches="tight", facecolor="white")
    return [p1, p2]


def write_report(result: BenchmarkResult) -> list[Path]:
    """Write ``runs.csv``, ``summary.json``, ``REPORT.md`` and (with matplotlib) two charts into
    ``result.output``; returns the paths written."""
    out = Path(result.output)
    out.mkdir(parents=True, exist_ok=True)
    csv_p = _write_runs_csv(result, out / "runs.csv")
    json_p = _write_summary(result, out / "summary.json")
    try:
        charts, note = _write_charts(result, out), None
    except ImportError:
        charts, note = [], NEED_VIZ
    md = out / "REPORT.md"
    md.write_text(_report_md(result, charts, note), encoding="utf-8")
    return [md, csv_p, json_p, *charts]
