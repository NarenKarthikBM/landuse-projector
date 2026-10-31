import csv
from pathlib import Path

import pytest
import yaml
from carsfmt import write_cars_tmp
from typer.testing import CliRunner

import landuse_projector
from landuse_projector import registry
from landuse_projector.allocate.cars import CARSParams
from landuse_projector.cli import app
from landuse_projector.config import CARSConfig

runner = CliRunner()


@pytest.fixture(autouse=True)
def _restore_registry():
    registry._ensure_loaded()
    pots, allocs = dict(registry._POTENTIALS), dict(registry._ALLOCATORS)
    yield
    registry._POTENTIALS.clear()
    registry._POTENTIALS.update(pots)
    registry._ALLOCATORS.clear()
    registry._ALLOCATORS.update(allocs)


def _ok(args):
    res = runner.invoke(app, [str(a) for a in args])
    assert res.exit_code == 0, res.output
    return res


@pytest.fixture
def data(tiny_experiment):
    return tiny_experiment.parent / "data"


@pytest.fixture
def potential(data, tmp_path):
    """Run expansion -> convert -> leas on the tiny data; returns the folder of potential bands."""
    _ok(["expansion", data / "lulc_t0.tif", data / "lulc_t1.tif", "--out", tmp_path / "x"])
    exp = tmp_path / "x" / "maps" / "expansion.tif"
    assert exp.is_file()
    _ok(["convert", exp, "--out", tmp_path / "x"])
    uc = tmp_path / "x" / "expansion_uint8.tif"
    assert uc.is_file()
    _ok(["leas", uc, "--drivers", data / "drivers", "--out", tmp_path / "pot",
         "--trees", 5, "--sample-rate", 0.5, "--threads", 2, "--seed", 3])
    assert (tmp_path / "pot" / "model" / "driver_importance.csv").is_file()
    assert (tmp_path / "pot" / "model" / "training.csv").is_file()
    return tmp_path / "pot" / "maps"


CARS_YAML = {
    "method": "cars", "neighborhood": 3, "decay": 0.5, "expansion_coef": 0.1, "seed_fraction": 0.0001,
    "neighbor_weights": [1.0, 0.62, 0.26, 0.06, 0.52],
    "transition_matrix": [[1, 1, 1, 1, 1]] * 3 + [[1, 1, 1, 1, 0], [0, 0, 0, 0, 1]],
}


def test_version():
    res = _ok(["--version"])
    assert landuse_projector.__version__ in res.output


def test_help_lists_commands():
    out = _ok(["--help"]).output
    for name in ("convert", "expansion", "leas", "cars", "validate", "run", "import-cars"):
        assert name in out


def test_pipeline_commands(data, potential, tmp_path):
    assert sorted(p.name for p in potential.iterdir()) == [f"potential_{k}.tif" for k in range(1, 6)]
    params = tmp_path / "cars.yaml"
    params.write_text(yaml.safe_dump(CARS_YAML))
    sim_dir = tmp_path / "sim"
    res = _ok(["cars", data / "lulc_t1.tif", "--potential", potential, "--demand", data / "lulc_obs.tif",
               "--params", params, "--out", sim_dir, "--restrict", data / "restriction.tif", "--seed", 2])
    assert sorted(p.name for p in sim_dir.iterdir()) == ["maps", "model"]
    assert [p.name for p in (sim_dir / "maps").iterdir()] == ["simulated_1.tif"]
    assert (sim_dir / "model" / "transitions.csv").is_file()
    sim_file = sim_dir / "maps" / "simulated_1.tif"
    assert str(sim_file) in res.output
    val = sim_dir / "validation"
    _ok(["validate", "kappa", data / "lulc_obs.tif", sim_file])
    assert (val / "metrics.csv").is_file() and (val / "confusion.csv").is_file()
    _ok(["validate", "kappa", data / "lulc_obs.tif", sim_file, "--sampling", "sampled", "--rate", 0.5])
    res = _ok(["validate", "fom", data / "lulc_t1.tif", data / "lulc_obs.tif", sim_file])
    assert "Observed change" in res.output and "Class FoM 1:" in res.output
    with open(val / "metrics.csv", newline="") as f:
        keys = [r["metric"] for r in csv.DictReader(f)]
    assert "kappa" in keys and "fom" in keys
    assert {"fom_class1", "observed_change_pct", "simulated_change_pct"} <= set(keys)
    other = tmp_path / "X"
    _ok(["validate", "fom", data / "lulc_t1.tif", data / "lulc_obs.tif", sim_file, "--out", other])
    assert (other / "metrics.csv").is_file()


def test_validate_default_beside_sim_outside_maps(data, potential, tmp_path):
    params = tmp_path / "cars.yaml"
    params.write_text(yaml.safe_dump(CARS_YAML))
    _ok(["cars", data / "lulc_t1.tif", "--potential", potential, "--demand", data / "lulc_obs.tif",
         "--params", params, "--out", tmp_path / "s"])
    loose = tmp_path / "loose" / "SIM.tif"
    loose.parent.mkdir()
    loose.write_bytes((tmp_path / "s" / "maps" / "simulated_1.tif").read_bytes())
    _ok(["validate", "kappa", data / "lulc_obs.tif", loose])
    assert (loose.parent / "validation" / "metrics.csv").is_file()


def test_cars_potential_folder_expands(data, potential, tmp_path):
    explicit = [potential / f"potential_{k}.tif" for k in range(1, 6)]
    params = tmp_path / "cars.yaml"
    params.write_text(yaml.safe_dump(CARS_YAML))
    base = ["cars", data / "lulc_t1.tif", "--demand", data / "lulc_obs.tif", "--params", params]
    _ok(base + ["--potential", potential, "--out", tmp_path / "a"])
    args = [x for p in explicit for x in ("--potential", p)]
    _ok(base + args + ["--out", tmp_path / "b"])
    a = (tmp_path / "a" / "maps" / "simulated_1.tif").read_bytes()
    b = (tmp_path / "b" / "maps" / "simulated_1.tif").read_bytes()
    assert a == b


def test_cars_demand_table(data, potential, tmp_path):
    params = tmp_path / "cars.yaml"
    params.write_text(yaml.safe_dump(CARS_YAML))
    table = tmp_path / "d.csv"
    table.write_text("class,count\n" + "".join(f"{k},{180}\n" for k in range(1, 6)))
    _ok(["cars", data / "lulc_t1.tif", "--potential", potential, "--demand", table, "--params", params,
         "--out", tmp_path / "t"])


def test_run_and_runs_override(tiny_experiment):
    res = _ok(["run", tiny_experiment, "--runs", 1])
    out = tiny_experiment.parent / "out"
    assert (out / "summary.csv").is_file() and (out / "provenance.json").is_file()
    assert (out / "run_001" / "maps" / "simulated_1.tif").is_file()
    with open(out / "summary.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 1
    assert "run 1" in res.output
    again = runner.invoke(app, ["run", str(tiny_experiment)])
    assert again.exit_code != 0                         # existing output refused without --overwrite
    _ok(["run", tiny_experiment, "--runs", 1, "--overwrite"])


def test_run_progress_line_per_replicate(tiny_experiment):
    res = _ok(["run", tiny_experiment])
    lines = [ln for ln in res.output.splitlines() if ln.startswith("run ")]
    assert len(lines) == 2
    assert lines[0].startswith("run 1: done  FoM ") and lines[1].startswith("run 2: done  FoM ")


def test_run_zero_runs_refused_output_untouched(tiny_experiment):
    _ok(["run", tiny_experiment, "--runs", 1])
    out = tiny_experiment.parent / "out"
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    res = runner.invoke(app, ["run", str(tiny_experiment), "--runs", "0", "--overwrite"])
    assert res.exit_code != 0
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


def test_run_exit_code_on_failure(tiny_experiment):
    def boom(cfg, ctx, bands, demand):
        raise RuntimeError("boom")

    registry.register_allocator("cars", boom)
    res = runner.invoke(app, ["run", str(tiny_experiment), "--runs", 1])
    assert res.exit_code == 1
    assert "run 1 failed" in res.output


def test_import_cars_round_trip(tmp_path):
    p = CARSParams(neighborhood=5, patch_decay=0.7, expansion_coef=0.02, seed_fraction=0.001, threads=4,
                   neighborhood_weights=[1.0, 0.5, 0.25], transition_matrix=[[1, 1, 0], [0, 1, 1], [1, 1, 1]],
                   demand=[[10, 20, 30]], dev_type=2, dev_weight=0.4)
    tmp = write_cars_tmp(tmp_path / "CARSparameters.tmp", start_path="/d/start.tif",
                         potential_paths=[f"/d/p_band_{k}.tif" for k in (1, 2, 3)], out_path="/o/sim.tif",
                         constraint_path="/d/restrict.tif", params=p)
    out = tmp_path / "cars.yaml"
    res = _ok(["import-cars", tmp, "--out", out])
    text = out.read_text()
    assert "p_band_1.tif" in text and "[10, 20, 30]" in text
    cfg = CARSConfig.model_validate(yaml.safe_load(text))
    assert Path(cfg.start) == Path("/d/start.tif") and Path(cfg.restrict) == Path("/d/restrict.tif")
    assert cfg.to_params(demand=p.demand, seed=0) == p
    assert str(out) in res.output


def test_cli_benchmark(tiny_experiment, tmp_path):
    data = tiny_experiment.parent / "data"
    bench = tmp_path / "bench.yaml"
    bench.write_text(yaml.safe_dump({
        "experiment": str(tiny_experiment), "holdout": str(data / "lulc_obs.tif"),
        "methods": {"default": {}, "slow-decay": {"allocation": {"decay": 0.9}}},
        "runs": 5, "output": str(tmp_path / "bout")}), encoding="utf-8")
    res = _ok(["benchmark", bench, "--runs", "2"])
    assert any(w in res.output for w in ("better", "worse", "no detectable difference"))
    assert (tmp_path / "bout" / "REPORT.md").is_file()
    assert len(list((tmp_path / "bout" / "default").glob("run_[0-9]*"))) == 2
    bad = runner.invoke(app, ["benchmark", str(bench), "--runs", "101", "--overwrite"])
    assert bad.exit_code == 2


def test_cli_benchmark_verdict_counts_failures(tiny_experiment, tmp_path, monkeypatch):
    from landuse_projector import registry
    original = registry.get_allocator("cars")

    def flaky(cfg, ctx, bands, demand):
        if cfg.allocation.decay == 0.9 and ctx.index > 1:
            raise RuntimeError("boom")
        return original(cfg, ctx, bands, demand)

    monkeypatch.setitem(registry._ALLOCATORS, "cars", flaky)
    data = tiny_experiment.parent / "data"
    bench = tmp_path / "bench.yaml"
    bench.write_text(yaml.safe_dump({
        "experiment": str(tiny_experiment), "holdout": str(data / "lulc_obs.tif"),
        "methods": {"default": {}, "slow-decay": {"allocation": {"decay": 0.9}}},
        "runs": 2, "output": str(tmp_path / "bout")}), encoding="utf-8")
    res = _ok(["benchmark", bench])
    assert "slow-decay vs default: insufficient runs (slow-decay n = 1/2)" in res.output


def test_cli_tune_tiny(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    out = tmp_path / "tune_out"
    cfg = tmp_path / "tune.yaml"
    cfg.write_text(yaml.safe_dump({
        "experiment": str(exp), "period": {"t0": str(maps[0]), "t1": str(maps[1]),
                                           "target": str(maps[2])},
        "holdout": str(maps[3]), "output": str(out), "n_random": 2, "n_local": 0, "repeats": 1}),
        encoding="utf-8")
    res = _ok(["tune", cfg])
    assert "TUNE.md" in res.output and "best score" in res.output.lower()
    assert (out / "TUNE.md").exists() and (out / "best.yaml").exists()
    (out / "keep.txt").write_text("x")
    before = (out / "trials.csv").read_text()
    _ok(["tune", cfg])  # resume: nothing to rerun
    assert (out / "trials.csv").read_text() == before
    marker = out / "trial_001" / "marker.txt"
    marker.parent.mkdir(exist_ok=True)
    marker.write_text("x")
    _ok(["tune", cfg, "--overwrite"])
    assert not marker.exists()  # trial folder was deleted, so the trials were re-run
    assert (out / "keep.txt").exists() and (out / "TUNE.md").exists()
    assert len((out / "trials.csv").read_text().splitlines()) == 3


def test_cli_persist(make_tif, tmp_path):
    import numpy as np
    base = np.ones((4, 4), np.uint8)
    blip = base.copy()
    blip[0, 0] = 2
    paths = [make_tif(f"p{i}.tif", m, nodata=255) for i, m in enumerate([base, blip, base])]
    res = _ok(["persist", *paths, "--min-years", 2, "--out", tmp_path / "pout"])
    assert len(list((tmp_path / "pout").glob("*_persistent.tif"))) == 3
    assert "before" in res.output and "after" in res.output
