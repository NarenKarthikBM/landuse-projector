"""End-to-end checks on local reference data (skipped when reference/data/bhopal or the Bhopal example configs are missing)."""
import json
from pathlib import Path

import numpy as np
import pytest

from landuse_projector.benchmark import BenchmarkConfig, build_method_config, run_benchmark
from landuse_projector.benchmark_report import write_report
from landuse_projector.config import ExperimentConfig
from landuse_projector.evaluate.fom import fom
from landuse_projector.evaluate.kappa import kappa
from landuse_projector.io.raster import read_raster
from landuse_projector.pipeline import Experiment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reference" / "data" / "bhopal"
RUNS = ROOT / "reference" / "runs"
B0_DEMAND = {1: 428930, 2: 134597, 3: 33912, 4: 13877, 5: 28684}

pytestmark = [
    pytest.mark.bhopal,
    pytest.mark.skipif(not DATA.is_dir(), reason="private Bhopal data is not present"),
    pytest.mark.skipif(not (ROOT / "examples" / "bhopal.yaml").is_file(), reason="example configs are not in this repo"),
]


def _load(name: str, tmp_path: Path, **changes) -> ExperimentConfig:
    cfg = ExperimentConfig.from_yaml(ROOT / "examples" / name)
    return cfg.with_changes({"output": tmp_path / "out", **changes})


def test_bhopal_b2_end_to_end(tmp_path):
    cfg = _load("bhopal.yaml", tmp_path, runs=1)
    result = Experiment(cfg).run()
    assert [r.status for r in result.runs] == ["done"], [r.error for r in result.runs]
    sim = read_raster(result.runs[0].map_path).data
    counts = {k: int((sim == k).sum()) for k in B0_DEMAND}
    assert counts == B0_DEMAND
    assert 0.0 < result.runs[0].metrics["fom"] < 1.0


def test_bhopal_reference_potentials_within_reference_band(tmp_path):
    ref_dirs = [RUNS / f"B-CARS-REP-0{i}" for i in range(1, 6)]
    sims = [d / "outputs" / "simBhopal2020Simulation_1.tif" for d in ref_dirs]
    if not all((d / "manifest.yaml").is_file() and "status: done" in (d / "manifest.yaml").read_text()
               and s.is_file() for d, s in zip(ref_dirs, sims, strict=True)):
        pytest.skip("reference B-CARS-REP-01..05 are not all done")
    ini, truth = DATA / "lulc_2010.tif", DATA / "lulc_2020_observed.tif"
    ref_fom = np.array([fom(ini, truth, s).fom for s in sims])
    ref_kappa = np.array([kappa(s, truth, sampling="census").kappa for s in sims])

    cfg = _load("bhopal-plus-potentials.yaml", tmp_path)
    result = Experiment(cfg).run()
    assert len(result.runs) == 10 and not result.failed, [r.error for r in result.failed]
    port_fom = np.mean([r.metrics["fom"] for r in result.runs])
    port_kappa = np.mean([r.metrics["kappa"] for r in result.runs])
    for name, port, ref in (("FoM", port_fom, ref_fom), ("Kappa", port_kappa, ref_kappa)):
        m, sd = ref.mean(), ref.std(ddof=1)
        assert abs(port - m) <= 2 * sd, f"{name}: port mean {port:.5f} vs reference {m:.5f} +- 2*{sd:.5f}"


def test_bhopal_benchmark_runs(tmp_path):
    cfg = BenchmarkConfig.from_yaml(ROOT / "examples" / "bhopal-benchmark.yaml")
    cfg = BenchmarkConfig.model_validate({**cfg.model_dump(), "runs": 3, "output": tmp_path / "bench"})
    res = run_benchmark(cfg)
    assert set(res.stats) == {"plus", "plus-potentials"}
    assert all(st.n_done == 3 for st in res.stats.values())
    write_report(res)
    summary = json.loads((tmp_path / "bench" / "summary.json").read_text())
    assert 0.0 < summary["floor"]["share"] < 1.0
    assert summary["null_resolution"]["plus"] is None or isinstance(summary["null_resolution"]["plus"], int)


def test_bhopal_improvements_methods_build(tmp_path):
    from landuse_projector.benchmark import build_method_config

    cfg = BenchmarkConfig.from_yaml(ROOT / "examples" / "bhopal-improvements.yaml")
    assert list(cfg.methods) == ["plus", "plus+nbhd", "plus+pairs", "plus+rank", "plus+quantile", "gbm"]
    base = ExperimentConfig.from_yaml(cfg.experiment)
    for spec in cfg.method_specs():
        mcfg = build_method_config(base, spec, cfg.holdout, cfg.runs, tmp_path)
        assert mcfg.runs == 30
    assert build_method_config(base, cfg.method_specs()[-1], cfg.holdout, 1, tmp_path).potential.method == "gbm"


def test_bhopal_tune_example_loads():
    if not (DATA / "lulc_2005.tif").exists():
        pytest.skip("needs reference/data/bhopal/lulc_2005.tif (mid-point map, same product)")
    from landuse_projector.tune.config import TuneConfig

    cfg = TuneConfig.from_yaml(ROOT / "examples" / "bhopal-tune.yaml")
    assert Path(cfg.period.t0).resolve() == (DATA / "lulc_2000.tif").resolve()
    assert Path(cfg.period.t1).resolve() == (DATA / "lulc_2005.tif").resolve()
    assert Path(cfg.period.target).resolve() == (DATA / "lulc_2010.tif").resolve()
    assert Path(cfg.holdout).resolve() == (DATA / "lulc_2020_observed.tif").resolve()


def test_bhopal_tune_example_loads_with_stand_in_2005(tmp_path):
    import shutil

    import yaml

    from landuse_projector.tune.config import TuneConfig

    stand_in = tmp_path / "lulc_2005_standin.tif"
    shutil.copy(DATA / "lulc_2010.tif", stand_in)
    data = yaml.safe_load((ROOT / "examples" / "bhopal-tune.yaml").read_text(encoding="utf-8"))
    ex = ROOT / "examples"
    data["experiment"] = str((ex / data["experiment"]).resolve())
    for k in ("t0", "target"):
        data["period"][k] = str((ex / data["period"][k]).resolve())
    data["period"]["t1"] = str(stand_in)
    data["holdout"] = str((ex / data["holdout"]).resolve())
    data["output"] = str(tmp_path / "tuning")
    path = tmp_path / "bhopal-tune.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    cfg = TuneConfig.from_yaml(path)
    assert Path(cfg.period.t0).resolve() == (DATA / "lulc_2000.tif").resolve()
    assert Path(cfg.period.t1).resolve() == stand_in.resolve()
    assert Path(cfg.period.target).resolve() == (DATA / "lulc_2010.tif").resolve()
    assert Path(cfg.holdout).resolve() == (DATA / "lulc_2020_observed.tif").resolve()
    assert Path(cfg.output).resolve() == (tmp_path / "tuning").resolve()


def test_bhopal_series_example_loads():
    series = ROOT / "reference" / "data" / "bhopal-glc"
    if not series.is_dir():
        pytest.skip("needs the yearly series in reference/data/bhopal-glc")
    cfg = BenchmarkConfig.from_yaml(ROOT / "examples" / "bhopal-series" / "benchmark.yaml")
    base = ExperimentConfig.from_yaml(Path(cfg.experiment))
    assert list(cfg.methods) == ["a-2000-2010", "b-2005-2010", "c-pooled", "c-pooled-persistent"]
    assert len(cfg.floor_maps) == 21
    for spec in cfg.method_specs():
        assert build_method_config(base, spec, cfg.holdout, 1, ROOT / "out").runs == 1
