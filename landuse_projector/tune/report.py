"""Outputs of ``lup tune``: ``best.yaml``, ``benchmark.yaml`` and ``TUNE.md``."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from landuse_projector.config import ExperimentConfig
from landuse_projector.tune.search import TuneResult, _rank_key
from landuse_projector.tune.space import to_overrides

__all__ = ["write_tune_outputs"]

TOP_N = 10


def _fmt(v: float) -> str:
    return "n/a" if not math.isfinite(v) else f"{v:.4f}"


def _param_text(point: dict) -> str:
    return ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                     for k, v in point.items())


def write_tune_outputs(result: TuneResult) -> list[Path]:
    """Write ``best.yaml`` and ``benchmark.yaml`` (when a trial finished) and ``TUNE.md``."""
    cfg = result.config
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    overrides: dict | None = None
    if result.best is not None:
        base = ExperimentConfig.from_yaml(cfg.experiment)
        overrides = to_overrides(result.best.point, base)
        paths.append(base.with_changes(overrides).to_yaml(out / "best.yaml"))
        bench = {"experiment": str(Path(cfg.experiment).absolute()),
                 "holdout": str(Path(cfg.holdout).absolute()),
                 "methods": {"default": {}, "tuned": overrides},
                 "reference": "default", "runs": 30,
                 "output": str((out / "benchmark").absolute())}
        path = out / "benchmark.yaml"
        path.write_text(yaml.safe_dump(bench, sort_keys=False), encoding="utf-8")
        paths.append(path)
    md = out / "TUNE.md"
    md.write_text(_markdown(result, overrides), encoding="utf-8")
    paths.append(md)
    return paths


def _markdown(result: TuneResult, overrides: dict | None) -> str:
    cfg = result.config
    budget = (cfg.n_random + cfg.n_local) * cfg.repeats
    failed = sum(1 for t in result.trials if t.status == "failed")
    lines = ["# Tune", "", "## Setup", "",
             f"- Experiment: `{cfg.experiment}`",
             f"- Tuning period: `{cfg.period.t0}` -> `{cfg.period.t1}`, scored against "
             f"`{cfg.period.target}`",
             f"- Holdout (never read by tuning): `{cfg.holdout}`",
             f"- Search: {cfg.search}; {cfg.n_random} random + {cfg.n_local} local trials x "
             f"{cfg.repeats} repeats = {budget} runs",
             f"- seed: {cfg.seed}", f"- shape_weight: {cfg.shape_weight}",
             f"- churn_weight: {cfg.churn_weight}", "",
             f"## Top {TOP_N} trials", ""]
    done = sorted((t for t in result.trials if t.status == "done"), key=_rank_key)[:TOP_N]
    lines += ["| Trial | Score | FoM mean ± sd | Shape penalty | Churn | Parameters |",
              "|---|---|---|---|---|---|"]
    for t in done:
        lines.append(f"| {t.index} | {_fmt(t.score)} | {_fmt(t.fom_mean)} ± {_fmt(t.fom_sd)} | "
                     f"{_fmt(t.shape_penalty)} | {_fmt(t.churn)} | {_param_text(t.point)} |")
    lines += ["", f"Failed trials: {failed}", ""]
    lines += [f"Note: {n}" for n in result.notes]
    lines += ["## Best overrides", ""]
    if overrides is None:
        lines += ["No trial finished, so there is no best setting.", ""]
    else:
        lines += ["```yaml", yaml.safe_dump(overrides, sort_keys=False).rstrip(), "```", ""]
    lines += ["## Next step", "",
              f"Run `lup benchmark {Path(cfg.output) / 'benchmark.yaml'}` to compare default and "
              "tuned on the holdout; the tuned setting becomes a recommendation only if its "
              "verdict is 'better' and not within map error.", ""]
    return "\n".join(lines)
