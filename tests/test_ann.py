import csv

import numpy as np
import pytest
import yaml

from landuse_projector import Experiment, ExperimentConfig
from landuse_projector.io.raster import read_raster
from landuse_projector.potential.ann import ANNParams, run_ann

H = W = 24


def _split_map(make_tif):
    """Class 1 on the left half, class 2 on the right; one driver is the column index, another noise."""
    rows, cols = np.mgrid[0:H, 0:W]
    m = np.where(cols < W // 2, 1, 2).astype(np.uint8)
    m[0, 0] = 255                                      # nodata cell
    lulc = make_tif("lulc.tif", m, nodata=255)
    make_tif("drivers/col.tif", cols.astype(np.float32), nodata=-9999.0)
    noise = np.random.default_rng(0).random((H, W)).astype(np.float32)
    noise[5, 5] = -9999.0                              # driver nodata cell
    make_tif("drivers/noise.tif", noise, nodata=-9999.0)
    return lulc, lulc.parent / "drivers", m


def test_probabilities_sum_to_one_and_learn_the_split(make_tif, tmp_path):
    lulc, drivers, m = _split_map(make_tif)
    res = run_ann(lulc, drivers, tmp_path / "out", ANNParams(sample_rate=0.5, seed=1), 2)
    p1, p2 = (read_raster(p).data for p in res.band_paths)
    valid = p1 != -9999.0
    assert not valid[0, 0] and not valid[5, 5]
    assert valid.sum() == H * W - 2
    assert np.allclose(p1[valid] + p2[valid], 1.0)
    assert p1[10, 1] > 0.9 and p2[10, W - 2] > 0.9
    assert res.accuracy > 0.95
    assert res.drivers == ["col", "noise"]
    assert [p.name for p in res.band_paths] == ["potential_1.tif", "potential_2.tif"]


def test_same_seed_same_bands(make_tif, tmp_path):
    lulc, drivers, _ = _split_map(make_tif)
    a = run_ann(lulc, drivers, tmp_path / "a", ANNParams(sample_rate=0.3, seed=5), 2)
    b = run_ann(lulc, drivers, tmp_path / "b", ANNParams(sample_rate=0.3, seed=5), 2)
    for pa, pb in zip(a.band_paths, b.band_paths, strict=True):
        assert (read_raster(pa).data == read_raster(pb).data).all()


def test_uniform_sampling_takes_the_same_count_per_class(make_tif, tmp_path):
    rows, cols = np.mgrid[0:H, 0:W]
    m = np.where(cols < 4, 1, 2).astype(np.uint8)       # class 1 is small
    lulc = make_tif("lulc.tif", m, nodata=255)
    make_tif("drivers/col.tif", cols.astype(np.float32), nodata=-9999.0)
    params = ANNParams(sample_rate=0.2, sampling="uniform", seed=2)
    res = run_ann(lulc, lulc.parent / "drivers", tmp_path / "out", params, 2)
    want = -(-round(0.2 * H * W) // 2)
    assert res.samples.tolist() == [want, want]
    rnd = run_ann(lulc, lulc.parent / "drivers", tmp_path / "r",
                  ANNParams(sample_rate=0.2, seed=2), 2)
    assert rnd.samples[0] < rnd.samples[1]


def test_a_class_without_samples_gets_zero(make_tif, tmp_path):
    lulc, drivers, _ = _split_map(make_tif)
    with pytest.warns(RuntimeWarning, match="class 3 has no training cell"):
        res = run_ann(lulc, drivers, tmp_path / "out", ANNParams(sample_rate=0.5, seed=1), 3)
    p3 = read_raster(res.band_paths[2]).data
    assert (p3[p3 != -9999.0] == 0).all()


def test_one_class_is_refused(make_tif, tmp_path):
    m = np.ones((H, W), np.uint8)
    lulc = make_tif("lulc.tif", m, nodata=255)
    make_tif("drivers/x.tif", np.random.default_rng(0).random((H, W)).astype(np.float32))
    with pytest.raises(ValueError, match="at least 2"):
        run_ann(lulc, lulc.parent / "drivers", tmp_path / "out", ANNParams(), 2)


def _ann_inertia(path):
    d = yaml.safe_load(path.read_text())
    d["potential"] = {"method": "ann", "drivers": "data/drivers", "sample_rate": 0.3}
    alloc = d["allocation"]
    d["allocation"] = {"method": "inertia", "start": alloc["start"], "restrict": alloc["restrict"],
                       "neighbor_weights": alloc["neighbor_weights"],
                       "transition_matrix": alloc["transition_matrix"]}
    path.write_text(yaml.safe_dump(d))
    return path


def test_pipeline_runs_ann_and_inertia(tiny_experiment):
    cfg_path = _ann_inertia(tiny_experiment)
    res = Experiment.from_yaml(cfg_path).run()
    assert [o.status for o in res.runs] == ["done", "done"]
    run = res.output / "run_001"
    assert (run / "maps" / "potential_1_cropland.tif").is_file()
    assert not (res.output / "shared" / "maps" / "expansion.tif").exists()
    with open(run / "model" / "ann_training.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[-1]["class"] == "all" and float(rows[-1]["accuracy"]) > 0
    with open(run / "model" / "inertia.csv", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 5
    assert (run / "model" / "transitions.csv").is_file()
    o = res.runs[0]
    assert o.stop_reason == "deviation_zero"
    assert "fom" in o.metrics and "kappa" in o.metrics
    sim = read_raster(o.map_path).data
    obs = read_raster(cfg_path.parent / "data" / "lulc_obs.tif").data
    assert np.bincount(sim.ravel(), minlength=6)[1:6].tolist() == \
        np.bincount(obs.ravel(), minlength=6)[1:6].tolist()


def test_ann_potential_feeds_cars_and_leas_feeds_inertia(tiny_experiment):
    d = yaml.safe_load(tiny_experiment.read_text())
    cfg = ExperimentConfig.model_validate(
        {**d, "potential": {"method": "ann", "drivers": "data/drivers"}},
        context={"base_dir": tiny_experiment.parent})
    assert cfg.allocation.method == "cars" and cfg.potential.method == "ann"
    _ann_inertia(tiny_experiment)
    d = yaml.safe_load(tiny_experiment.read_text())
    d["potential"] = {"method": "leas", "drivers": "data/drivers", "n_trees": 5, "sample_rate": 0.5,
                      "threads": 2}
    d["runs"] = 1
    tiny_experiment.write_text(yaml.safe_dump(d))
    res = Experiment.from_yaml(tiny_experiment).run()
    assert res.runs[0].status == "done"


def test_config_checks_inertia_matrices(tiny_experiment):
    _ann_inertia(tiny_experiment)
    d = yaml.safe_load(tiny_experiment.read_text())
    base = tiny_experiment.parent
    for bad, match in ((dict(neighborhood=4), "odd"),
                       (dict(conversion_cost=[[0.5] * 5] * 4), "5 x 5"),
                       (dict(conversion_cost=[[2.0] * 5] * 5), r"\[0, 1\]"),
                       (dict(neighbor_weights=[1.0]), "neighbor_weights")):
        with pytest.raises(ValueError, match=match):
            ExperimentConfig.model_validate({**d, "allocation": {**d["allocation"], **bad}},
                                            context={"base_dir": base})


def test_memory_plan_preflight_and_tune_space_know_the_new_methods(tiny_experiment, make_tif):
    from landuse_projector.memory import plan_memory
    from landuse_projector.pipeline import preflight_problems
    from landuse_projector.tune.space import default_space

    cfg = ExperimentConfig.from_yaml(_ann_inertia(tiny_experiment))
    plan = plan_memory(cfg)
    assert {"ann", "inertia", "evaluate"} <= set(plan.stages)
    assert "expansion" not in plan.stages and "cars" not in plan.stages
    assert preflight_problems(cfg) == []
    make_tif("data/drivers/off_grid.tif", np.zeros((10, 10), np.float32))
    assert any("off_grid.tif" in q and "ANN training map" in q for q in preflight_problems(cfg))
    keys = [p.key for p in default_space(5, True, "inertia", "ann")]
    assert keys[0] == "allocation.neighborhood" and "allocation.decay" not in keys
    assert {"potential.hidden", "potential.sample_rate"} <= set(keys)
