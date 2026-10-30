import csv
import json
import logging
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from landuse_projector import Experiment, ExperimentConfig, registry
from landuse_projector.io.raster import read_raster, write_raster
from landuse_projector.outputs import potential_name


@pytest.fixture(autouse=True)
def _restore_registry():
    registry._ensure_loaded()
    pots, allocs = dict(registry._POTENTIALS), dict(registry._ALLOCATORS)
    yield
    registry._POTENTIALS.clear()
    registry._POTENTIALS.update(pots)
    registry._ALLOCATORS.clear()
    registry._ALLOCATORS.update(allocs)


def _edit(path, fn):
    d = yaml.safe_load(path.read_text())
    fn(d)
    path.write_text(yaml.safe_dump(d))
    return path


BAND_NAMES = ["potential_1_cropland.tif", "potential_2_forest.tif", "potential_3_grassland.tif",
              "potential_4_water.tif", "potential_5_built_up.tif"]


def _sim(res, r):
    return res.output / f"run_{r:03d}" / "maps" / "simulated_1.tif"


def test_runs_and_writes_outputs(tiny_experiment):
    res = Experiment.from_yaml(tiny_experiment).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    assert res.failed == []
    with open(res.output / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert {"run", "seed", "status", "error", "stop_reason", "iterations",
            "fom", "fom_a", "fom_b", "fom_c", "fom_d", "kappa", "oa", "transition_1_5"} <= rows[0].keys()
    rec = json.loads((res.output / "provenance.json").read_text())
    assert {"python", "landuse_projector", "numpy", "scikit-learn", "numba", "rasterio",
            "pydantic"} <= rec["versions"].keys()
    assert rec["config"]["seed"] == 7 and "validate" in rec["config"]
    assert {"started", "finished", "files"} <= rec.keys()
    assert "run_001/maps/simulated_1.tif" in rec["files"]
    assert "summary.csv" in rec["files"]
    assert not any("Parameterfile" in f for f in rec["files"])
    for r in res.runs:
        assert r.metrics["iterations"] >= 1
        assert r.stop_reason in ("deviation_zero", "deviation_unchanged", "five_rises", "max_iterations")
        assert r.map_path == _sim(res, r.index) and r.map_path.is_file()
        assert 0.0 <= r.metrics["fom"] <= 1.0
        assert all(isinstance(v, float) for v in r.metrics.values())
        assert sorted(p.name for p in (res.output / f"run_{r.index:03d}" / "maps").iterdir()) == [
            *BAND_NAMES, "simulated_1.tif"]
        assert not (res.output / f"run_{r.index:03d}" / "Parameterfile").exists()
    # shared expansion, converted to uint8 (unchanged cells -> 255) under its final name
    exp = read_raster(res.output / "shared" / "maps" / "expansion.tif")
    assert exp.dtype == "uint8" and exp.nodata == 255


def test_same_config_same_maps(tiny_experiment, tmp_path):
    a = Experiment.from_yaml(tiny_experiment).run()
    _edit(tiny_experiment, lambda d: d.update(output="out2"))
    b = Experiment.from_yaml(tiny_experiment).run()
    assert a.output != b.output
    for r in (1, 2):
        assert _sim(a, r).read_bytes() == _sim(b, r).read_bytes()
    assert [r.seed for r in a.runs] == [r.seed for r in b.runs]


def test_replicates_differ(tiny_experiment):
    res = Experiment.from_yaml(tiny_experiment).run()
    assert res.runs[0].seed != res.runs[1].seed
    m1, m2 = read_raster(_sim(res, 1)).data, read_raster(_sim(res, 2)).data
    assert not np.array_equal(m1, m2)


def test_unknown_class_code_fails_early(tiny_experiment):
    def four_classes(d):
        d["classes"] = {1: "a", 2: "b", 3: "c", 4: "d"}
        d["allocation"]["neighbor_weights"] = [1.0, 1.0, 1.0, 1.0]
        d["allocation"]["transition_matrix"] = [[1] * 4] * 4
    _edit(tiny_experiment, four_classes)
    exp = Experiment.from_yaml(tiny_experiment)
    with pytest.raises(ValueError, match=r"lulc_t0\.tif.*\b5\b"):
        exp.run()
    assert not (exp.config.output / "run_001").exists()
    assert not (exp.config.output / "shared").exists()


def test_existing_output_refused_then_overwritten(tiny_experiment):
    first = Experiment.from_yaml(tiny_experiment).run()          # runs: 2
    assert (first.output / "run_002" / "maps" / "simulated_1.tif").is_file()
    keep = first.output / "notes.txt"
    keep.write_text("mine")
    in_run = first.output / "run_002" / "my_notes.txt"          # inside a pipeline-owned folder
    in_run.write_text("goes with the folder")
    with pytest.raises(FileExistsError, match=r"overwrite=True.*--overwrite"):
        Experiment.from_yaml(tiny_experiment).run()
    _edit(tiny_experiment, lambda d: d.update(runs=1))
    second = Experiment.from_yaml(tiny_experiment).run(overwrite=True)
    assert [r.status for r in second.runs] == ["done"]
    assert not (second.output / "run_002").exists()       # the pipeline's folders are replaced
    assert keep.read_text() == "mine"                     # user files at the root are kept
    rec = json.loads((second.output / "provenance.json").read_text())
    assert rec["status"] == "done"
    assert "run_001/maps/simulated_1.tif" in rec["files"]
    assert not any(f.startswith("run_002/") for f in rec["files"])
    assert "notes.txt" not in rec["files"]
    with open(second.output / "summary.csv", newline="") as f:
        assert [row["run"] for row in csv.DictReader(f)] == ["1"]


def test_existing_output_without_user_files_leaves_no_empty_run_folder(tiny_experiment):
    Experiment.from_yaml(tiny_experiment).run()
    _edit(tiny_experiment, lambda d: d.update(runs=1))
    res = Experiment.from_yaml(tiny_experiment).run(overwrite=True)
    assert not (res.output / "run_002").exists()


def test_future_drivers_feed_update_bands_to_allocator(tiny_experiment, make_tif):
    received = []
    original = registry.get_allocator("cars")

    def recording(cfg, ctx, bands, demand):
        received.append([Path(b).name for b in bands])
        return original(cfg, ctx, bands, demand)

    registry.register_allocator("cars", recording)
    make_tif("data/future/slope_planned.tif", np.full((30, 30), 2.0, np.float32), nodata=-9999.0,
             dtype="float32")
    _edit(tiny_experiment, lambda d: (
        d["potential"].update(future_drivers={"slope.tif": "data/future/slope_planned.tif"}),
        d.update(runs=1)))
    res = Experiment.from_yaml(tiny_experiment).run()
    assert [r.status for r in res.runs] == ["done"], res.runs[0].error
    assert received == [BAND_NAMES]
    maps = res.output / "run_001" / "maps"
    assert sorted(p.name for p in maps.glob("potential_baseline_*")) == [
        n.replace("potential_", "potential_baseline_") for n in BAND_NAMES]
    assert sorted(p.name for p in maps.iterdir()) == sorted(
        [*BAND_NAMES, *(n.replace("potential_", "potential_baseline_") for n in BAND_NAMES),
         "simulated_1.tif"])


def test_failed_replicate_recorded_others_kept(tiny_experiment):
    original = registry.get_allocator("cars")

    def flaky(cfg, ctx, bands, demand):
        if ctx.index == 1:
            raise RuntimeError("boom in run 1")
        return original(cfg, ctx, bands, demand)

    registry.register_allocator("cars", flaky)
    res = Experiment.from_yaml(tiny_experiment).run()
    r1, r2 = res.runs
    assert r1.status == "failed" and r1.error == "RuntimeError: boom in run 1"
    assert r1.map_path is None and r1.metrics == {}
    assert r2.status == "done" and r2.map_path.is_file()
    assert res.failed == [r1]
    with open(res.output / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["status"] == "failed" and rows[0]["error"] == "RuntimeError: boom in run 1"
    assert rows[1]["status"] == "done" and rows[1]["fom"] != ""


def test_precomputed_potential(tiny_experiment, monkeypatch):
    first = Experiment.from_yaml(tiny_experiment).run()
    bands = [str(first.output / "run_001" / "maps" / n) for n in BAND_NAMES]

    def precomputed(d):
        d["potential"] = {"method": "precomputed", "bands": bands}
        d["output"] = "out_pre"
        d["runs"] = 1
    _edit(tiny_experiment, precomputed)

    def no_leas(*a, **k):
        raise AssertionError("LEAS must not run")
    monkeypatch.setattr(registry, "run_leas", no_leas)
    res = Experiment.from_yaml(tiny_experiment).run()
    assert [r.status for r in res.runs] == ["done"]
    assert res.runs[0].map_path.is_file()
    assert not (res.output / "run_001" / "maps" / BAND_NAMES[0]).exists()


def test_plugin_via_registry(tiny_experiment):
    seen = {}

    def const(cfg, ctx):
        seen["value"] = cfg.potential.options["value"]
        seen["config_dir"] = ctx.config_dir
        grid = read_raster(cfg.allocation.start).grid
        out = []
        for k in range(1, len(cfg.classes) + 1):
            arr = np.full((grid.height, grid.width), cfg.potential.options["value"], np.uint8)
            out.append(write_raster(ctx.maps_dir / f"const_{k}.tif", arr, grid, "uint8", 0))
        return out

    registry.register_potential("const", const)
    _edit(tiny_experiment, lambda d: d.update(potential={"method": "const", "value": 128}, runs=1))
    res = Experiment.from_yaml(tiny_experiment).run()
    assert [r.status for r in res.runs] == ["done"], res.runs[0].error
    assert seen == {"value": 128, "config_dir": tiny_experiment.parent}
    assert (res.output / "run_001" / "maps" / "const_5.tif").is_file()


def test_unregistered_plugin_named_at_run_start(tiny_experiment):
    _edit(tiny_experiment, lambda d: d.update(potential={"method": "nosuch"}))
    exp = Experiment.from_yaml(tiny_experiment)
    with pytest.raises(ValueError, match="nosuch"):
        exp.run()
    assert not exp.config.output.exists()


def test_shared_potential_when_not_replicated(tiny_experiment, monkeypatch):
    calls = []
    real = registry.run_leas

    def counting(*a, **k):
        calls.append(a[2])
        return real(*a, **k)
    monkeypatch.setattr(registry, "run_leas", counting)
    _edit(tiny_experiment, lambda d: d.update(replicate_potential=False))
    res = Experiment.from_yaml(tiny_experiment).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    assert len(calls) == 1 and calls[0] == res.output / "shared" / "maps"
    shared = res.output / "shared"
    assert sorted(p.name for p in (shared / "maps").glob("potential_*")) == sorted(BAND_NAMES)
    assert sorted(p.name for p in (shared / "model").iterdir()) == ["driver_importance.csv",
                                                                     "training.csv"]
    for r in (1, 2):
        run = res.output / f"run_{r:03d}"
        assert sorted(p.name for p in (run / "maps").iterdir()) == ["simulated_1.tif"]
        assert sorted(p.name for p in (run / "model").iterdir()) == ["transitions.csv"]


def test_lulc_input_skips_expansion(tiny_experiment, monkeypatch):
    seen = []
    real = registry.run_leas

    def spy(*a, **k):
        seen.append(a[0])
        return real(*a, **k)
    monkeypatch.setattr(registry, "run_leas", spy)
    _edit(tiny_experiment, lambda d: (d["potential"].update(input="lulc"), d.update(runs=1)))
    res = Experiment.from_yaml(tiny_experiment).run()
    assert [r.status for r in res.runs] == ["done"], res.runs[0].error
    assert seen == [ExperimentConfig.from_yaml(tiny_experiment).calibration.t1]
    assert not (res.output / "shared" / "maps").exists()


# ---------------------------------------------------------------- preflight (I1)

def _no_output(exp):
    out = exp.config.output
    assert not (out / "run_001").exists() and not (out / "shared").exists()
    assert not (out / "provenance.json").exists() and not (out / "run.log").exists()


def test_int16_map_fails_preflight(tiny_experiment, make_tif):
    t1 = read_raster(tiny_experiment.parent / "data" / "lulc_t1.tif").data
    make_tif("data/lulc_t0_i16.tif", t1.astype(np.int16), nodata=255, dtype="int16")
    _edit(tiny_experiment, lambda d: d["calibration"].update(t0="data/lulc_t0_i16.tif"))
    exp = Experiment.from_yaml(tiny_experiment)
    with pytest.raises(ValueError, match=r"lulc_t0_i16\.tif.*int16.*lup convert"):
        exp.run()
    _no_output(exp)


def test_misaligned_restrict_and_two_problems_listed(tiny_experiment, make_tif):
    from affine import Affine
    make_tif("data/restrict_shifted.tif", np.ones((30, 30), np.uint8), nodata=255, dtype="uint8",
             transform=Affine(100, 0, 50, 0, -100, 8000))
    make_tif("data/obs_i16.tif", np.ones((30, 30), np.int16), nodata=255, dtype="int16")
    _edit(tiny_experiment, lambda d: (d["allocation"].update(restrict="data/restrict_shifted.tif"),
                                      d["validate"].update(observed="data/obs_i16.tif")))
    exp = Experiment.from_yaml(tiny_experiment)
    with pytest.raises(ValueError) as ei:
        exp.run()
    msg = str(ei.value)
    assert "2 input problem(s)" in msg
    assert "allocation.restrict" in msg and "restrict_shifted.tif" in msg and "grid" in msg
    assert "obs_i16.tif" in msg and "int16" in msg
    _no_output(exp)


def test_misaligned_driver_fails_preflight(tiny_experiment, make_tif):
    make_tif("data/drivers/small.tif", np.ones((10, 10), np.float32), dtype="float32")
    exp = Experiment.from_yaml(tiny_experiment)
    with pytest.raises(ValueError, match=r"driver .*small\.tif.*grid"):
        exp.run()
    _no_output(exp)


def test_missing_precomputed_band_fails_preflight(tiny_experiment):
    bands = [str(tiny_experiment.parent / f"nope_{k}.tif") for k in range(1, 6)]
    _edit(tiny_experiment, lambda d: d.update(potential={"method": "precomputed", "bands": bands}))
    exp = Experiment.from_yaml(tiny_experiment)
    with pytest.raises(ValueError, match=r"(?s)5 input problem.*nope_1\.tif: file not found"):
        exp.run()
    _no_output(exp)


def test_snapshots_without_matplotlib_fail_preflight(tiny_experiment, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "matplotlib", None)     # import matplotlib -> ImportError
    _edit(tiny_experiment, lambda d: d.update(snapshots={"every": 1}))
    exp = Experiment.from_yaml(tiny_experiment)
    with pytest.raises(ValueError, match=r"snapshots.*viz"):
        exp.run()
    _no_output(exp)


# ---------------------------------------------------------------- interrupted runs (I5)

def test_interrupted_run_leaves_running_record(tiny_experiment, monkeypatch):
    from landuse_projector import pipeline

    def broken(*a, **k):
        raise RuntimeError("expansion broke")
    monkeypatch.setattr(pipeline, "land_expansion", broken)
    exp = Experiment.from_yaml(tiny_experiment)
    with pytest.raises(RuntimeError, match="expansion broke"):
        exp.run()
    out = exp.config.output
    rec = json.loads((out / "provenance.json").read_text())
    assert rec["status"] == "failed" and rec["finished"] is not None
    assert {"run.log", "provenance.json"} <= set(rec["files"])
    assert rec["config"]["seed"] == 7 and len(rec["runs"]) == 2 and "started" in rec
    assert "expansion broke" in (out / "run.log").read_text()
    # stale pipeline output from the broken run, and a user file at the root
    (out / "shared" / "maps").mkdir(parents=True, exist_ok=True)
    (out / "shared" / "maps" / "stale.tif").write_text("x")
    (out / "run_001").mkdir(exist_ok=True)
    (out / "run_001" / "stale.txt").write_text("x")
    (out / "notes.txt").write_text("mine")
    monkeypatch.undo()
    with pytest.raises(FileExistsError):
        Experiment.from_yaml(tiny_experiment).run()
    res = Experiment.from_yaml(tiny_experiment).run(overwrite=True)
    assert [r.status for r in res.runs] == ["done", "done"]
    assert not (out / "shared" / "maps" / "stale.tif").exists()
    assert not (out / "run_001" / "stale.txt").exists()
    assert (out / "notes.txt").read_text() == "mine"
    rec = json.loads((out / "provenance.json").read_text())
    assert rec["status"] == "done"
    assert set(rec["files"]) == {p.relative_to(out).as_posix() for p in out.rglob("*")
                                 if p.is_file() and p.name != "notes.txt"}


def test_summary_csv_uses_unix_line_ends(tiny_experiment):
    res = Experiment.from_yaml(tiny_experiment).run()
    assert b"\r" not in (res.output / "summary.csv").read_bytes()


def test_record_status_failed_when_every_run_fails(tiny_experiment):
    def boom(cfg, ctx, bands, demand):
        raise RuntimeError("boom")
    registry.register_allocator("cars", boom)
    res = Experiment.from_yaml(tiny_experiment).run()
    assert json.loads((res.output / "provenance.json").read_text())["status"] == "failed"


def test_on_run_end_called_per_replicate(tiny_experiment):
    seen = []
    Experiment.from_yaml(tiny_experiment).run(on_run_end=lambda o: seen.append((o.index, o.status)))
    assert seen == [(1, "done"), (2, "done")]


def test_same_maps_with_any_thread_count(tiny_experiment):
    def threads(n, out):
        return lambda d: (d["potential"].update(threads=n), d["allocation"].update(threads=n),
                          d.update(output=out))
    _edit(tiny_experiment, threads(1, "t1"))
    a = Experiment.from_yaml(tiny_experiment).run()
    _edit(tiny_experiment, threads(4, "t4"))
    b = Experiment.from_yaml(tiny_experiment).run()
    for r in (1, 2):
        assert _sim(a, r).read_bytes() == _sim(b, r).read_bytes()


def test_potential_seconds_recorded(tiny_experiment):
    res = Experiment.from_yaml(tiny_experiment).run()
    assert all(o.metrics["potential_seconds"] > 0 for o in res.runs)
    head = (res.output / "summary.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "potential_seconds" in head.split(",")


def test_shared_potential_seconds_same_for_every_run(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes({"replicate_potential": False})
    res = Experiment(cfg).run()
    assert len({o.metrics["potential_seconds"] for o in res.runs}) == 1


def test_rescale_feeds_allocator(tiny_experiment):
    seen = []
    real = registry._ALLOCATORS["cars"]

    def spy(cfg, ctx, bands, demand):
        seen.append([Path(b).name for b in bands])
        return real(cfg, ctx, bands, demand)

    registry._ALLOCATORS["cars"] = spy
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes({"potential": {"rescale": "rank"}})
    res = Experiment(cfg).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    assert seen and all(names == BAND_NAMES for names in seen)
    for r in (1, 2):
        maps = res.output / f"run_{r:03d}" / "maps"
        assert sorted(p.name for p in maps.iterdir()) == [*BAND_NAMES, "simulated_1.tif"]
        assert all(read_raster(maps / n).dtype == "float64" for n in BAND_NAMES)


def test_neighbourhood_drivers_run(tiny_experiment):
    seen = []
    real = registry._ALLOCATORS["cars"]

    def spy(cfg, ctx, bands, demand):
        seen.append([Path(b).name for b in bands])
        return real(cfg, ctx, bands, demand)

    registry._ALLOCATORS["cars"] = spy
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes(
        {"potential": {"neighbourhood_drivers": {"radii_m": [100, 300]}}})
    res = Experiment(cfg).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    assert seen and all(names == BAND_NAMES for names in seen)
    assert len(list((res.output / "run_001" / "maps").glob("potential_baseline_*"))) == 5
    assert len(list((res.output / "shared" / "drivers" / "drivers").iterdir())) == 13
    assert not (res.output / "shared" / "neighbourhood").exists()


def test_gbm_potential_runs(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes(
        {"potential": {"method": "gbm", "drivers": "data/drivers", "n_trees": 20,
                       "sample_rate": 0.5}})
    res = Experiment(cfg).run()
    assert [r.status for r in res.runs] == ["done", "done"]


def _nested_spy(seen):
    real = registry._ALLOCATORS["cars"]

    def spy(cfg, ctx, bands, demand):
        seen.append([[Path(b).name for b in row] for row in bands])
        return real(cfg, ctx, bands, demand)

    registry._ALLOCATORS["cars"] = spy


def test_per_transition_runs_end_to_end(tiny_experiment):
    seen = []
    _nested_spy(seen)
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes(
        {"potential": {"per_transition": True}})
    res = Experiment(cfg).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    assert seen and all(len(b) == 5 and all(len(row) == 5 for row in b) for b in seen)
    assert seen[0][0][1] == "potential_1_cropland_to_2_forest.tif"
    assert seen[0][4][4] == "potential_5_built_up_to_5_built_up.tif"
    maps = res.output / "run_001" / "maps"
    assert len(list(maps.glob("potential_*_to_*"))) == 25
    assert sorted(p.name for p in maps.iterdir() if "_to_" not in p.name) == ["simulated_1.tif"]
    assert sorted(p.name for p in (res.output / "run_001" / "model").iterdir()) == [
        "pair_fits.csv", "transitions.csv"]


def test_per_transition_with_rescale_and_nbhd(tiny_experiment):
    seen = []
    _nested_spy(seen)
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes(
        {"potential": {"per_transition": True, "rescale": "rank",
                       "neighbourhood_drivers": {"radii_m": [100]}}})
    res = Experiment(cfg).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    assert seen and all(len(b) == 5 and all(len(row) == 5 for row in b) for b in seen)
    assert seen[0][0][1] == "potential_1_cropland_to_2_forest.tif"
    assert len(list((res.output / "run_001" / "maps").glob("potential_*"))) == 25


# ---------------------------------------------------------------- calibration.periods (Plan E T3)

def _periods_yaml(exp, periods, **top):
    def fn(d):
        d["calibration"]["periods"] = periods
        d.update(top)
    return _edit(exp, fn)


def test_periods_run_end_to_end(tiny_four_maps, monkeypatch):
    exp, (t0, t1, t2, t3) = tiny_four_maps
    seen = []
    real = registry.run_leas

    def spy(*a, **k):
        seen.append(a[0])
        return real(*a, **k)
    monkeypatch.setattr(registry, "run_leas", spy)
    _periods_yaml(exp, [{"t0": "data/lulc_t0.tif", "t1": "data/lulc_t1.tif", "weight": 1},
                        {"t0": "data/lulc_t1.tif", "t1": "data/lulc_t2.tif", "weight": 2}],
                  demand={"method": "from_map", "map": "data/lulc_t3.tif"},
                  validate={"observed": "data/lulc_t3.tif"})
    _edit(exp, lambda d: d["allocation"].update(start="data/lulc_t2.tif"))
    res = Experiment.from_yaml(exp).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    names = sorted(p.name for p in (res.output / "shared" / "maps").iterdir())
    assert names == ["expansion_p1.tif", "expansion_p2.tif"]
    assert len(seen) == 2 and [w for _, w in seen[0]] == [1, 2]
    assert [Path(p).name for p, _ in seen[0]] == ["expansion_p1.tif", "expansion_p2.tif"]


def test_single_period_equals_no_periods(tiny_experiment, tmp_path):
    base = Experiment.from_yaml(tiny_experiment).run()
    ref = [read_raster(_sim(base, r)).data for r in (1, 2)]
    ref_bands = read_raster(base.output / "run_001" / "maps" / BAND_NAMES[0]).data
    _periods_yaml(tiny_experiment,
                  [{"t0": "data/lulc_t0.tif", "t1": "data/lulc_t1.tif", "weight": 1}],
                  output="out_periods")
    res = Experiment.from_yaml(tiny_experiment).run()
    assert res.output != base.output
    for r in (1, 2):
        assert np.array_equal(read_raster(_sim(res, r)).data, ref[r - 1])
    band = read_raster(res.output / "run_001" / "maps" / BAND_NAMES[0]).data
    assert np.array_equal(band, ref_bands)


def test_period_map_misaligned_fails_preflight(tiny_four_maps, make_tif):
    from affine import Affine
    exp, (t0, t1, t2, t3) = tiny_four_maps
    t2_data = read_raster(t2).data
    make_tif("data/lulc_t2_shifted.tif", t2_data, nodata=255, dtype="uint8",
             transform=Affine(100, 0, 50, 0, -100, 8000))
    make_tif("data/lulc_t2_i16.tif", t2_data.astype(np.int16), nodata=255, dtype="int16")
    bad = t2_data.copy()
    bad[0, 0] = 9
    make_tif("data/lulc_t2_code9.tif", bad, nodata=255, dtype="uint8")
    _periods_yaml(exp, [{"t0": "data/lulc_t0.tif", "t1": "data/lulc_t1.tif"},
                        {"t0": "data/lulc_t1.tif", "t1": "data/lulc_t2_shifted.tif"},
                        {"t0": "data/lulc_t1.tif", "t1": "data/lulc_t2_i16.tif"},
                        {"t0": "data/lulc_t1.tif", "t1": "data/lulc_t2_code9.tif"}])
    exp_ = Experiment.from_yaml(exp)
    with pytest.raises(ValueError) as ei:
        exp_.run()
    msg = str(ei.value)
    assert "calibration.periods[2].t1" in msg and "lulc_t2_shifted.tif" in msg and "grid" in msg
    assert "calibration.periods[3].t1" in msg and "int16" in msg
    assert "lulc_t2_code9.tif: codes [9]" in msg
    _no_output(exp_)


def test_demand_stages_run_one_map_per_stage(tiny_experiment):
    seen = []
    real = registry._ALLOCATORS["cars"]

    def spy(cfg, ctx, bands, demand):
        seen.append(demand)
        return real(cfg, ctx, bands, demand)

    registry._ALLOCATORS["cars"] = spy
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes(
        {"demand": {"stages": [{"reach": [2, 3, 4], "buffer": 1}]}})
    res = Experiment(cfg).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    demand = seen[0]
    assert len(demand) == 2 and sum(demand[0]) == sum(demand[1])
    obs = np.bincount(read_raster(cfg.validate_.observed).data.ravel(), minlength=6)[1:6].tolist()
    assert demand[1] == obs
    for r in res.runs:
        assert r.map_path.name == "simulated_2.tif"
        assert (r.map_path.parent / "simulated_1.tif").is_file()
    rows = list(csv.DictReader((res.output / "run_001" / "model" / "transitions.csv").open()))
    assert {row["stage"] for row in rows} == {"1", "2"} and len(rows) == 50


def test_stop_reason_reports_first_stage_that_missed(tiny_experiment, monkeypatch):
    from landuse_projector.allocate import cars as cars_mod
    real = cars_mod.run_cars

    def fake(*a, **k):
        res = real(*a, **k)
        res.stages[0].stop_reason = "five_rises"
        return res

    monkeypatch.setattr(registry, "run_cars", fake)
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes(
        {"demand": {"stages": [{"reach": [2, 3, 4], "buffer": 1}]}})
    res = Experiment(cfg).run()
    assert all(r.stop_reason == "five_rises" for r in res.runs)


def test_demand_stages_auto_records_plan(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment).with_changes({"demand": {"stages": "auto"}})
    res = Experiment(cfg).run()
    assert [r.status for r in res.runs] == ["done", "done"]
    rec = json.loads((res.output / "provenance.json").read_text())
    plan = rec["demand_stages"]
    assert set(plan) == {"stages", "why", "rows"} and len(plan["rows"]) == len(plan["stages"]) + 1
    assert all(r.map_path.name == f"simulated_{len(plan['rows'])}.tif" for r in res.runs)


# ---------------------------------------------------------------- output layout

def test_layout(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    res = Experiment(cfg).run()
    out = res.output
    top = sorted(p.name for p in out.iterdir())
    assert top == ["provenance.json", "run.log", "run_001", "run_002", "shared", "summary.csv"]
    run = out / "run_001"
    assert sorted(p.name for p in run.iterdir()) == ["maps", "model", "validation"]
    assert sorted(p.name for p in (run / "maps").iterdir()) == [
        *[potential_name(k, cfg.classes) for k in range(1, 6)], "simulated_1.tif"]
    assert sorted(p.name for p in (run / "model").iterdir()) == ["driver_importance.csv", "training.csv", "transitions.csv"]
    assert sorted(p.name for p in (run / "validation").iterdir()) == ["confusion.csv", "metrics.csv"]
    assert [p.name for p in (out / "shared" / "maps").iterdir()] == ["expansion.tif"]
    assert not any(out.rglob("*.tmp")) and not any(out.rglob("Parameterfile"))


def test_provenance(tiny_experiment):
    res = Experiment.from_yaml(tiny_experiment).run()
    prov = json.loads((res.output / "provenance.json").read_text())
    assert prov["status"] == "done"
    assert set(prov) >= {"started", "finished", "versions", "config", "runs", "files"}
    ExperimentConfig.model_validate(prov["config"])
    r1 = prov["runs"][0]
    assert set(r1) == {"run", "seed_potential", "seed_allocation", "status", "error", "stop_reason",
                       "iterations", "potential_seconds"}
    assert "run_001/maps/simulated_1.tif" in prov["files"] and "summary.csv" in prov["files"]


def test_run_log(tiny_experiment):
    res = Experiment.from_yaml(tiny_experiment).run()
    text = (res.output / "run.log").read_text()
    assert "[setup]" in text and "[run 1]" in text and "[run 2]" in text
    assert "Deviation:" in text and "RMSE" in text           # CARS and LEAS progress lines
    assert re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", text)


def test_log_handler_removed_on_failure(tiny_experiment):
    def boom(cfg, ctx, bands, demand):
        raise RuntimeError("boom")
    registry.register_allocator("cars", boom)          # the module's registry-restore fixture undoes it
    res = Experiment.from_yaml(tiny_experiment).run()
    assert all(r.status == "failed" for r in res.runs)
    assert "boom" in (res.output / "run.log").read_text()
    # pytest 9 puts its own FileHandler on non-propagating loggers, so look for run.log only.
    assert not [h for name in ("landuse_projector", "landuse_projector.progress")
                for h in logging.getLogger(name).handlers
                if isinstance(h, logging.FileHandler) and h.baseFilename.endswith("run.log")]


def test_warning_reaches_caller_and_log(tiny_experiment):
    original = registry.get_allocator("cars")
    def warns(cfg, ctx, bands, demand):
        warnings.warn("stage 1 stopped at max_iterations", RuntimeWarning, stacklevel=2)
        return original(cfg, ctx, bands, demand)
    registry.register_allocator("cars", warns)
    with pytest.warns(RuntimeWarning, match="max_iterations"):
        res = Experiment.from_yaml(tiny_experiment).run()
    assert "max_iterations" in (res.output / "run.log").read_text()


def test_legacy_output_refused_then_cleared(tiny_experiment):
    out = ExperimentConfig.from_yaml(tiny_experiment).output
    (out / "run_001" / "outputs").mkdir(parents=True)
    (out / "run_record.json").write_text('{"files": ["runs.csv"]}')
    (out / "runs.csv").write_text("x")
    (out / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        Experiment.from_yaml(tiny_experiment).run()
    Experiment.from_yaml(tiny_experiment).run(overwrite=True)
    assert not (out / "run_record.json").exists() and not (out / "runs.csv").exists()
    assert not (out / "run_001" / "outputs").exists() and (out / "keep.txt").exists()


def test_metrics_files(tiny_experiment):
    res = Experiment.from_yaml(tiny_experiment).run()
    rows = dict(csv.reader((res.output / "run_001" / "validation" / "metrics.csv").open()))
    assert rows.pop("metric") == "value"
    assert {"kappa", "oa", "fom"} <= set(rows) and "potential_seconds" not in rows
    assert float(rows["fom"]) == res.runs[0].metrics["fom"]


def test_log_levels_restored(tiny_experiment):
    loggers = [logging.getLogger(n) for n in ("landuse_projector", "landuse_projector.progress")]
    before = [(lg.level, list(lg.handlers)) for lg in loggers]
    Experiment.from_yaml(tiny_experiment).run()
    assert [(lg.level, list(lg.handlers)) for lg in loggers] == before


def _confusion(path):
    rows = list(csv.reader(path.open()))
    assert rows[0][:2] == ["observed_class", "observed_name"]
    return np.array([[int(v) for v in r[2:]] for r in rows[1:]])


def test_confusion_is_census_matrix(tiny_experiment):
    from landuse_projector.evaluate.kappa import kappa_arrays
    res = Experiment.from_yaml(tiny_experiment).run()
    obs = read_raster(tiny_experiment.parent / "data" / "lulc_obs.tif")
    for r in res.runs:
        k = kappa_arrays(read_raster(r.map_path).data, obs.data, 255, 5)
        got = _confusion(res.output / f"run_{r.index:03d}" / "validation" / "confusion.csv")
        assert np.array_equal(got, k.matrix.T)            # rows = observed classes
        assert k.kappa == r.metrics["kappa"]


def test_confusion_is_sampled_matrix_with_sampled_kappa(tiny_experiment):
    from landuse_projector.evaluate.kappa import kappa
    from landuse_projector.rng import make_stream
    _edit(tiny_experiment, lambda d: (d["validate"].update(kappa_sampling="sampled", kappa_rate=0.5),
                                      d.update(runs=1)))
    res = Experiment.from_yaml(tiny_experiment).run()
    r = res.runs[0]
    k = kappa(r.map_path, tiny_experiment.parent / "data" / "lulc_obs.tif", sampling="sampled",
              rate=0.5, stream=make_stream("pcg64", r.seed))
    assert k.kappa == r.metrics["kappa"]
    got = _confusion(res.output / "run_001" / "validation" / "confusion.csv")
    assert np.array_equal(got, k.matrix.T)
    rows = dict(csv.reader((res.output / "run_001" / "validation" / "metrics.csv").open()))
    assert {"kappa_census", "oa_census"} <= set(rows)


def test_no_observed_no_validation_folder(tiny_experiment):
    _edit(tiny_experiment, lambda d: (d.pop("validate"), d.update(runs=1)))
    res = Experiment.from_yaml(tiny_experiment).run()
    assert [r.status for r in res.runs] == ["done"], res.runs[0].error
    assert sorted(p.name for p in (res.output / "run_001").iterdir()) == ["maps", "model"]
