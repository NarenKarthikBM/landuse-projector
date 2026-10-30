import math
import sys

import pytest
import yaml

from landuse_projector.benchmark import BenchmarkConfig
from landuse_projector.config import ExperimentConfig
from landuse_projector.tune.config import TuneConfig
from landuse_projector.tune.objective import TrialResult
from landuse_projector.tune.report import write_tune_outputs
from landuse_projector.tune.search import TRIALS_CSV, TuneResult, run_tune


def _cfg(tmp_path, tiny_four_maps, **over):
    exp, maps = tiny_four_maps
    data = {"experiment": str(exp), "period": {"t0": str(maps[0]), "t1": str(maps[1]),
                                               "target": str(maps[2])},
            "holdout": str(maps[3]), "output": str(tmp_path / "tune_out"), "seed": 7}
    data.update(over)
    path = tmp_path / "tune.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return TuneConfig.from_yaml(path)


def _fake_result(cfg):
    n = len(ExperimentConfig.from_yaml(cfg.experiment).classes)

    def point(i):
        p = {"allocation.decay": 0.1 * i, "allocation.expansion_coef": 0.05,
             "allocation.seed_fraction": 1e-4, "allocation.neighborhood": 5}
        p.update({f"allocation.neighbor_weights[{k}]": 0.5 for k in range(n)})
        return p

    trials = [TrialResult(i, point(i), 0.01 * i, 0.02 * i, 0.001, 0.1, 5, "done", None, 1.0)
              for i in range(1, 13)]
    trials.append(TrialResult(13, point(13), -math.inf, math.nan, math.nan, math.nan, 0,
                              "failed", "boom", 0.0))
    best = max((t for t in trials if t.status == "done"), key=lambda t: t.score)
    return TuneResult(cfg, trials, best, [])


def test_outputs_written(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps)
    res = _fake_result(cfg)
    paths = write_tune_outputs(res)
    assert sorted(p.name for p in paths) == ["TUNE.md", "benchmark.yaml", "best.yaml"]
    best = ExperimentConfig.from_yaml(cfg.output / "best.yaml")
    main = ExperimentConfig.from_yaml(cfg.experiment)
    assert best.allocation.decay == res.best.point["allocation.decay"]
    assert best.calibration == main.calibration
    assert best.allocation.neighborhood == 5


def test_benchmark_yaml_loads(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps)
    res = _fake_result(cfg)
    write_tune_outputs(res)
    bench = BenchmarkConfig.from_yaml(cfg.output / "benchmark.yaml")
    assert list(bench.methods) == ["default", "tuned"]
    assert bench.methods["default"] == {}
    assert bench.methods["tuned"]["allocation"]["decay"] == res.best.point["allocation.decay"]
    assert bench.reference == "default" and bench.runs == 30
    assert str(bench.holdout) == str(cfg.holdout)
    assert str(bench.experiment) == str(cfg.experiment)
    assert bench.output == cfg.output / "benchmark"


def test_tune_md_sections(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps)
    write_tune_outputs(_fake_result(cfg))
    md = (cfg.output / "TUNE.md").read_text(encoding="utf-8")
    for needle in ("# Tune", "## Setup", "shape_weight", "seed", "## Top 10 trials",
                   "## Best overrides", "allocation:", "Failed trials: 1", "## Next step",
                   "lup benchmark", "benchmark.yaml", "within map error", "'better'"):
        assert needle in md, needle
    rows = [ln for ln in md.split("## Top 10 trials")[1].split("##")[0].splitlines()
            if ln.startswith("|")]
    assert len(rows) == 2 + 10  # header, rule, ten trials


def test_no_best_still_writes_md(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps)
    res = TuneResult(cfg, [], None, [])
    paths = write_tune_outputs(res)
    assert [p.name for p in paths] == ["TUNE.md"]


def test_optuna_missing_message(tiny_four_maps, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)
    cfg = _cfg(tmp_path, tiny_four_maps, search="optuna")
    with pytest.raises(ValueError, match=r"pip install landuse-projector\[tune\]"):
        run_tune(cfg)


def test_optuna_runs(tiny_four_maps, tmp_path):
    pytest.importorskip("optuna")
    cfg = _cfg(tmp_path, tiny_four_maps, search="optuna", n_random=3, n_local=2,
               space=[{"path": "allocation.decay", "kind": "float", "low": 0.1, "high": 1.0}])

    def quad(base, period, point, repeats, seed, shape_weight, output, index, keep_maps=False,
             churn_weight=0.0):
        s = -(point["allocation.decay"] - 0.6) ** 2
        return TrialResult(index, point, s, s, 0.0, 0.0, repeats, "done", None, 0.0)

    res = run_tune(cfg, evaluate=quad)
    assert len(res.trials) == 5 and res.best is not None
    assert (cfg.output / TRIALS_CSV).read_text().count("optuna") == 5
    with pytest.raises(ValueError, match="resume"):
        run_tune(cfg, evaluate=quad)
