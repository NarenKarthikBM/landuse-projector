import csv
import math

import numpy as np
import pytest
import yaml

from landuse_projector import Experiment
from landuse_projector.evaluate.fom import fom_arrays
from landuse_projector.evaluate.kappa import kappa_arrays
from landuse_projector.evaluate.scorecard import null_resolution, score_run
from landuse_projector.io.raster import read_raster


def _maps(seed=3, shape=(20, 23), n=4):
    rng = np.random.default_rng(seed)
    initial = rng.integers(1, n + 1, shape).astype(np.uint8)
    truth = initial.copy()
    hit = rng.random(shape) < 0.2
    truth[hit] = rng.integers(1, n + 1, int(hit.sum()))
    sim = initial.copy()
    hit = rng.random(shape) < 0.2
    sim[hit] = rng.integers(1, n + 1, int(hit.sum()))
    for a in (initial, truth, sim):
        a[0, :3] = 255
    return initial, truth, sim


def test_score_run_resolution_one_matches_fom_and_kappa():
    initial, truth, sim = _maps()
    m = score_run(initial, truth, sim, 4, 255, 100.0 * 100.0, resolutions=(1,))
    f = fom_arrays(initial, truth, sim, 255, 4)
    k = kappa_arrays(sim, truth, 255, 4, sampling="census")
    assert (m["fom_a"], m["fom_b"], m["fom_c"], m["fom_d"]) == (f.a, f.b, f.c, f.d)
    assert m["fom"] == f.fom and m["fom_r1"] == f.fom
    assert m["producers"] == f.producers and m["users"] == f.users
    assert m["kappa"] == k.kappa
    assert m["oa"] == k.oa and m["agree_r1"] == k.oa
    assert all(isinstance(v, float) for v in m.values())


def test_score_run_keys():
    initial, truth, sim = _maps()
    m = score_run(initial, truth, sim, 4, 255, 900.0, resolutions=(1, 3))
    for k in ("fom", "fom_a", "fom_b", "fom_c", "fom_d", "producers", "users", "kappa", "oa",
              "fom_r1", "fom_r3", "agree_r1", "agree_r3", "class1_patch_count",
              "class4_mean_patch_area", "class2_largest_patch_index", "class3_edge_density",
              "transition_1_2", "transition_4_4", "fom_class1", "fom_class4",
              "observed_change_pct", "simulated_change_pct"):
        assert k in m, k
    assert "fom_r10" not in m and "transition_5_1" not in m and "fom_class5" not in m
    valid = initial != 255
    assert m["observed_change_pct"] == pytest.approx(100 * np.mean((initial != truth)[valid]))
    assert m["simulated_change_pct"] == pytest.approx(100 * np.mean((initial != sim)[valid]))
    assert m["agree_r3"] >= m["agree_r1"]
    assert m["transition_1_2"] == np.count_nonzero((initial == 1) & (sim == 2))


def test_score_run_default_resolutions():
    initial, truth, sim = _maps()
    m = score_run(initial, truth, sim, 4, 255, 1.0)
    assert {"fom_r1", "fom_r3", "fom_r10", "agree_r10"} <= m.keys()


def test_null_resolution():
    assert null_resolution({1: 0.90, 3: 0.95, 10: 0.97}, {1: 0.92, 3: 0.94, 10: 0.96}) == 3
    assert null_resolution({1: 0.90}, {1: 0.95}) is None
    assert null_resolution({10: 0.99, 1: 0.95}, {1: 0.90, 10: 0.98}) == 1   # smallest, any order


def _edit(path, fn):
    d = yaml.safe_load(path.read_text())
    fn(d)
    path.write_text(yaml.safe_dump(d))
    return path


def _rows(res):
    with open(res.output / "summary.csv", newline="") as f:
        return list(csv.DictReader(f))


def _metrics_file(res, r):
    path = res.output / f"run_{r:03d}" / "validation" / "metrics.csv"
    with open(path, newline="") as f:
        rows = dict(csv.reader(f))
    assert rows.pop("metric") == "value"
    return rows


def test_pipeline_metrics_unchanged_names(tiny_experiment):
    res = Experiment.from_yaml(tiny_experiment).run()
    rows = _rows(res)
    assert {"run", "seed", "status", "error", "stop_reason", "iterations", "fom", "fom_a", "fom_b",
            "fom_c", "fom_d", "kappa", "oa", "transition_1_5", "fom_r1", "agree_r1",
            "class1_patch_count"} <= rows[0].keys()
    assert "fom_r3" not in rows[0] and "kappa_census" not in rows[0]
    data = tiny_experiment.parent / "data"
    start, obs = read_raster(data / "lulc_t1.tif"), read_raster(data / "lulc_obs.tif")
    for r in res.runs:
        sim = read_raster(r.map_path).data
        f = fom_arrays(start.data, obs.data, sim, 255, 5)
        k = kappa_arrays(sim, obs.data, 255, 5)
        assert r.metrics["fom"] == f.fom and r.metrics["fom_b"] == f.b
        assert r.metrics["kappa"] == k.kappa and r.metrics["oa"] == k.oa
        assert float(rows[r.index - 1]["kappa"]) == k.kappa
        written = _metrics_file(res, r.index)
        assert float(written["kappa"]) == k.kappa and float(written["fom"]) == f.fom
        assert "kappa_census" not in written and "iterations" not in written
        assert not (r.map_path.parent.parent / "Parameterfile").exists()


def test_pipeline_resolutions_from_config(tiny_experiment):
    _edit(tiny_experiment, lambda d: d.update(runs=1, validate={"observed": "data/lulc_obs.tif",
                                                                 "resolutions": [1, 3]}))
    res = Experiment.from_yaml(tiny_experiment).run()
    assert {"fom_r1", "fom_r3", "agree_r3"} <= res.runs[0].metrics.keys()


def test_pipeline_sampled_kappa_keeps_sampled_value(tiny_experiment):
    _edit(tiny_experiment, lambda d: d.update(runs=1, validate={
        "observed": "data/lulc_obs.tif", "kappa_sampling": "sampled", "kappa_rate": 0.5}))
    res = Experiment.from_yaml(tiny_experiment).run()
    m = res.runs[0].metrics
    sim = read_raster(res.runs[0].map_path).data
    obs = read_raster(tiny_experiment.parent / "data" / "lulc_obs.tif").data
    census = kappa_arrays(sim, obs, 255, 5)
    assert m["kappa_census"] == census.kappa
    assert m["kappa"] != m["kappa_census"] and math.isfinite(m["kappa"])
    assert float(_rows(res)[0]["kappa"]) == m["kappa"]
    written = _metrics_file(res, 1)
    assert float(written["kappa"]) == m["kappa"]
    assert float(written["kappa_census"]) == census.kappa and float(written["oa_census"]) == census.oa


def test_resolutions_validated():
    from pydantic import ValidationError

    from landuse_projector.config import ValidateConfig
    assert ValidateConfig().resolutions == [1]
    with pytest.raises(ValidationError):
        ValidateConfig(resolutions=[1, 0])
    with pytest.raises(ValidationError):
        ValidateConfig(resolutions=[])
