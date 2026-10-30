import math

import pytest

from landuse_projector import ExperimentConfig, registry
from landuse_projector.tune.objective import (
    TunePeriod,
    build_trial_config,
    churn,
    evaluate_point,
    shape_penalty,
)

METRICS = ("patch_count", "mean_patch_area", "largest_patch_index", "edge_density")


def _lm(classes=(1, 2), **over):
    return {c: {m: over.get(m, 10.0) for m in METRICS} for c in classes}


def test_shape_penalty_zero_when_equal():
    assert shape_penalty(_lm(), _lm()) == 0.0


def test_shape_penalty_capped_and_averaged():
    sim = _lm()
    sim[1]["patch_count"] = 40.0          # 300 % off, capped at 1
    assert shape_penalty(sim, _lm()) == pytest.approx(1 / (2 * 4))


def test_shape_penalty_zero_observed():
    obs = _lm(patch_count=0.0)
    assert shape_penalty(_lm(patch_count=0.0), obs) == pytest.approx(
        shape_penalty(_lm(), _lm()))
    sim = _lm(patch_count=0.0)
    sim[1]["patch_count"] = 5.0
    assert shape_penalty(sim, obs) == pytest.approx(1 / 8)


def _period(maps):
    return TunePeriod(t0=maps[0], t1=maps[1], target=maps[2])


def test_evaluate_point_tiny(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    base = ExperimentConfig.from_yaml(exp)
    res = evaluate_point(base, _period(maps), {"allocation.decay": 0.6}, repeats=2, seed=5,
                         shape_weight=0.05, output=tmp_path / "tune", index=1)
    assert res.status == "done" and res.n_done == 2 and res.error is None
    assert res.score == pytest.approx(res.fom_mean - 0.05 * res.shape_penalty)
    assert res.churn >= 0.0
    trial = tmp_path / "tune" / "trial_001"
    assert (trial / "summary.csv").is_file() and (trial / "provenance.json").is_file()
    assert (trial / "run.log").is_file()
    assert not (trial / "run_001").exists()


def test_evaluate_point_all_runs_fail(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    base = ExperimentConfig.from_yaml(exp)
    original = registry.get_allocator("cars")

    def boom(cfg, ctx, bands, demand):
        raise RuntimeError("boom")

    registry.register_allocator("cars", boom)
    try:
        res = evaluate_point(base, _period(maps), {}, repeats=2, seed=5, shape_weight=0.05,
                             output=tmp_path / "tune", index=0)
    finally:
        registry.register_allocator("cars", original)
    assert res.status == "failed" and res.score == -math.inf
    assert "boom" in res.error and res.n_done == 0


def test_trial_config_drops_base_periods(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    base = ExperimentConfig.from_yaml(exp).with_changes(
        {"calibration": {"periods": [{"t0": maps[0], "t1": maps[1]},
                                     {"t0": maps[1], "t1": maps[2]}]}})
    assert base.calibration.periods is not None
    cfg = build_trial_config(base, _period(maps), {}, repeats=1, seed=5,
                             output=tmp_path / "tune", index=1)
    assert cfg.calibration.periods is None
    assert (cfg.calibration.t0, cfg.calibration.t1) == (maps[0], maps[1])


def test_churn_is_excess_change_over_net_need():
    assert churn(3372, 3372) == 0.0
    assert churn(1000, 3372) == 0.0                   # under-change is not churn
    assert churn(18000, 3000) == pytest.approx(5.0)
    assert churn(10, 0) == pytest.approx(9.0)         # nothing needed: counted as if 1 cell were


def test_evaluate_point_churn_weight(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    base = ExperimentConfig.from_yaml(exp)
    point = {"allocation.decay": 0.95, "allocation.expansion_coef": 0.9}   # churns on these maps
    a = evaluate_point(base, _period(maps), point, repeats=2, seed=5, shape_weight=0.05,
                       output=tmp_path / "a", index=1)
    b = evaluate_point(base, _period(maps), point, repeats=2, seed=5, shape_weight=0.05,
                       output=tmp_path / "b", index=1, churn_weight=0.5)
    assert a.churn == b.churn > 0.0
    assert b.score == pytest.approx(a.score - 0.5 * a.churn)


def test_trial_config_drops_demand_stages(tiny_four_maps, tmp_path):
    # a stage plan belongs to the target period's demand, not to the tuning period
    exp, maps = tiny_four_maps
    base = ExperimentConfig.from_yaml(exp).with_changes(
        {"demand": {"stages": [{"reach": [2], "buffer": 1}]}})
    cfg = build_trial_config(base, _period(maps), {}, 2, 5, tmp_path, 1)
    assert cfg.demand.stages is None
