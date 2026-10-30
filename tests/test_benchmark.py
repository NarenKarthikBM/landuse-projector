import warnings

import numpy as np
import pytest

from landuse_projector import registry
from landuse_projector.benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
    compare_methods,
    run_benchmark,
)
from landuse_projector.config import ExperimentConfig


def test_identical_samples_no_difference():
    x = np.random.default_rng(1).normal(0.25, 0.01, 30)
    c = compare_methods(x, x.copy(), seed=0)
    assert c.verdict == "no detectable difference"
    assert c.diff == 0.0
    assert c.ci95[0] <= 0.0 <= c.ci95[1]


def test_clear_shift_is_better_and_worse():
    rng = np.random.default_rng(2)
    ref = rng.normal(0.25, 0.01, 30)
    a = rng.normal(0.30, 0.01, 30)
    better = compare_methods(a, ref, 0)
    assert better.verdict == "better"
    assert better.diff > 0 and better.ci95[0] > 0
    assert better.p_mannwhitney < 0.001
    assert better.ref_sd == pytest.approx(np.std(ref, ddof=1))
    assert compare_methods(ref, a, 0).verdict == "worse"


def test_bootstrap_is_seeded():
    rng = np.random.default_rng(3)
    ref, a = rng.normal(0.25, 0.01, 20), rng.normal(0.26, 0.01, 20)
    assert compare_methods(a, ref, 5).ci95 == compare_methods(a, ref, 5).ci95
    assert compare_methods(a, ref, 5).ci95 != compare_methods(a, ref, 6).ci95


def test_shift_smaller_than_ref_sd_is_no_difference():
    # Many runs make the CI narrow: it excludes 0, yet the shift is below the run-to-run sd.
    rng = np.random.default_rng(4)
    ref = rng.normal(0.25, 0.01, 100)
    a = ref + 0.005
    c = compare_methods(a, ref, 0)
    assert c.ci95[0] > 0
    assert c.diff < c.ref_sd
    assert c.verdict == "no detectable difference"


def test_zero_spread_methods():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref, a = np.full(5, 0.2), np.full(5, 0.3)
        assert compare_methods(a, ref, 0).verdict == "better"
        assert compare_methods(ref, a, 0).verdict == "worse"
        same = compare_methods(ref, ref.copy(), 0)
    assert same.verdict == "no detectable difference"
    assert same.p_mannwhitney == 1.0


def test_insufficient_runs():
    c = compare_methods(np.array([0.3]), np.array([0.2, 0.25]), 0)
    assert c.verdict == "insufficient runs"
    assert compare_methods(np.array([0.3, 0.31]), np.array([]), 0).verdict == "insufficient runs"


def _benchmark(tiny_experiment, tmp_path, methods, runs=3, **extra) -> BenchmarkConfig:
    data = tiny_experiment.parent / "data"
    return BenchmarkConfig(experiment=tiny_experiment, holdout=data / "lulc_obs.tif",
                           methods=methods, runs=runs, output=tmp_path / "bench", **extra)


def test_run_benchmark_tiny(tiny_experiment, tmp_path):
    cfg = _benchmark(tiny_experiment, tmp_path,
                     {"default": {}, "slow-decay": {"allocation": {"decay": 0.9}}})
    res = run_benchmark(cfg)
    assert isinstance(res, BenchmarkResult)
    assert set(res.stats) == {"default", "slow-decay"}
    for name in ("default", "slow-decay"):
        st = res.stats[name]
        assert (st.n_done, st.n_failed) == (3, 0)
        lo, hi = st.ci95["fom"]
        assert lo <= st.mean["fom"] <= hi
        assert st.sd["fom"] >= 0
        assert {"agree_r1", "agree_r3", "agree_r10"} <= set(st.mean)
        for r in (1, 2, 3):
            assert (cfg.output / name / f"run_{r:03d}").is_dir()
    assert len(res.comparisons) == 1
    c = res.comparisons[0]
    assert (c.method, c.reference, c.metric) == ("slow-decay", "default", "fom")
    assert c.diff == pytest.approx(res.stats["slow-decay"].mean["fom"] - res.stats["default"].mean["fom"])
    assert "agree_r1" in res.null_scores
    # the no-change map is the start map, so nothing is simulated as change
    assert res.null_scores["fom_b"] == 0.0
    assert set(res.null_resolution) == {"default", "slow-decay"}
    # floor defaults to calibration t0, t1 and the holdout
    assert res.floor is not None and res.floor.changed > 0
    assert c.within_map_error in (True, False)
    # the tiny experiment takes demand from the holdout
    assert any("true amounts given" in n for n in res.notes)


def test_run_benchmark_scores_at_benchmark_resolutions(tiny_experiment, tmp_path):
    cfg = _benchmark(tiny_experiment, tmp_path, {"default": {}}, runs=1, resolutions=[1, 2])
    res = run_benchmark(cfg)
    assert {"agree_r1", "agree_r2"} <= set(res.stats["default"].mean)
    assert "agree_r10" not in res.stats["default"].mean
    assert res.comparisons == []


def test_floor_none_with_two_maps(tiny_experiment, tmp_path):
    data = tiny_experiment.parent / "data"
    cfg = _benchmark(tiny_experiment, tmp_path, {"default": {}, "b": {}}, runs=2,
                     floor_maps=[data / "lulc_t0.tif", data / "lulc_t1.tif"])
    res = run_benchmark(cfg)
    assert res.floor is None
    assert res.comparisons[0].within_map_error is None


def test_failed_runs_excluded_from_stats(tiny_experiment, tmp_path, monkeypatch):
    original = registry.get_allocator("cars")

    def flaky(cfg, ctx, bands, demand):
        if cfg.allocation.decay == 0.9 and ctx.index > 1:
            raise RuntimeError("boom")
        return original(cfg, ctx, bands, demand)

    monkeypatch.setitem(registry._ALLOCATORS, "cars", flaky)
    cfg = _benchmark(tiny_experiment, tmp_path,
                     {"default": {}, "slow-decay": {"allocation": {"decay": 0.9}}})
    res = run_benchmark(cfg)
    st = res.stats["slow-decay"]
    assert (st.n_done, st.n_failed) == (1, 2)
    assert st.sd["fom"] == 0.0
    assert st.mean["fom"] == res.runs["slow-decay"][0].metrics["fom"]
    assert res.comparisons[0].verdict == "insufficient runs"
    assert res.run_counts(res.comparisons[0]) == " (slow-decay n = 1/3)"


def test_holdout_clash_refused_before_any_run(tiny_experiment, tmp_path):
    data = tiny_experiment.parent / "data"
    cfg = _benchmark(tiny_experiment, tmp_path,
                     {"default": {}, "bad": {"allocation": {"restrict": str(data / "lulc_obs.tif")}}})
    with pytest.raises(ValueError, match="allocation.restrict"):
        run_benchmark(cfg)
    assert not (cfg.output / "default").exists()


def test_previous_results_refused_unless_overwrite(tiny_experiment, tmp_path):
    cfg = _benchmark(tiny_experiment, tmp_path, {"default": {}, "b": {}}, runs=1)
    run_benchmark(cfg)
    for name in ("default", "b"):
        assert (cfg.output / name / "provenance.json").is_file()
        assert (cfg.output / name / "summary.csv").is_file()
    marker = cfg.output / "default" / "run_001" / "marker"
    marker.write_text("x")
    cfg2 = _benchmark(tiny_experiment, tmp_path, {"b": {}, "default": {}}, runs=1)
    with pytest.raises(FileExistsError, match="overwrite"):
        run_benchmark(cfg2)
    assert marker.exists()          # nothing ran, nothing was cleared
    res = run_benchmark(cfg2, overwrite=True)
    assert res.stats["default"].n_done == 1


def test_old_layout_record_counts_as_previous_result(tiny_experiment, tmp_path):
    cfg = _benchmark(tiny_experiment, tmp_path, {"default": {}}, runs=1)
    (cfg.output / "default").mkdir(parents=True)
    (cfg.output / "default" / "run_record.json").write_text("{}")
    with pytest.raises(FileExistsError, match="overwrite"):
        run_benchmark(cfg)


def test_null_scores_use_pipeline_convention(tiny_experiment, tmp_path):
    from landuse_projector.pipeline import score_against_observed

    base = ExperimentConfig.from_yaml(tiny_experiment)
    cfg = _benchmark(tiny_experiment, tmp_path, {"default": {}}, runs=1)
    res = run_benchmark(cfg)
    scored = base.with_changes({"validate": {"observed": cfg.holdout,
                                             "resolutions": cfg.resolutions}})
    expected = score_against_observed(scored, base.allocation.start)
    assert list(res.null_scores) == list(expected)
    np.testing.assert_array_equal(list(res.null_scores.values()), list(expected.values()))


@pytest.mark.parametrize("problem", ["missing", "misaligned"])
def test_bad_floor_map_refused_before_any_run(tiny_experiment, tmp_path, make_tif, problem):
    data = tiny_experiment.parent / "data"
    if problem == "missing":
        bad = data / "no_such_map.tif"
    else:
        bad = make_tif("data/small.tif", np.ones((10, 10), np.uint8), nodata=255, dtype="uint8")
    cfg = _benchmark(tiny_experiment, tmp_path, {"default": {}, "b": {}}, runs=1,
                     floor_maps=[data / "lulc_t0.tif", data / "lulc_t1.tif", bad])
    with pytest.raises(ValueError, match=bad.name):
        run_benchmark(cfg)
    assert not (cfg.output / "default").exists()
    assert not (cfg.output / "b").exists()


def test_nan_fom_is_insufficient_runs():
    ok = np.array([0.2, 0.25, 0.3])
    assert compare_methods(np.array([0.3, np.nan, 0.31]), ok, 0).verdict == "insufficient runs"
    assert compare_methods(ok, np.array([np.nan, 0.2, 0.2]), 0).verdict == "insufficient runs"


@pytest.mark.parametrize("problem", ["unknown plugin", "missing band", "missing restrict"])
def test_every_method_checked_before_any_run(tiny_experiment, tmp_path, problem):
    data = tiny_experiment.parent / "data"
    bad = {"unknown plugin": {"potential": {"method": "no_such_plugin"}},
           "missing band": {"potential": {"method": "precomputed",
                                          "bands": [str(data / f"nope_{k}.tif") for k in range(5)]}},
           "missing restrict": {"allocation": {"restrict": str(data / "nope.tif")}}}[problem]
    cfg = _benchmark(tiny_experiment, tmp_path, {"default": {}, "bad": bad}, runs=1)
    with pytest.raises(ValueError, match="no method was run") as e:
        run_benchmark(cfg)
    assert "  - bad: " in str(e.value)
    assert "default:" not in str(e.value)
    assert {"unknown plugin": "no_such_plugin", "missing band": "nope_1.tif",
            "missing restrict": "nope.tif"}[problem] in str(e.value)
    assert not (cfg.output / "default").exists()


def test_problems_of_all_methods_reported_together(tiny_experiment, tmp_path):
    data = tiny_experiment.parent / "data"
    cfg = _benchmark(tiny_experiment, tmp_path,
                     {"a": {"allocation": {"restrict": str(data / "nope.tif")}},
                      "b": {"allocation": {"restrict": str(data / "lulc_obs.tif")}}}, runs=1)
    with pytest.raises(ValueError, match="2 problem") as e:
        run_benchmark(cfg)
    assert "a: allocation.restrict" in str(e.value) and "b: holdout" in str(e.value)
    assert not cfg.output.exists()


def _obs_counts(tiny_experiment) -> dict[int, int]:
    from landuse_projector.io.raster import read_raster
    obs = read_raster(tiny_experiment.parent / "data" / "lulc_obs.tif").data
    return {k: int((obs == k).sum()) for k in range(1, 6)}


@pytest.mark.parametrize("equal", [True, False])
def test_demand_table_equal_to_holdout_noted(tiny_experiment, tmp_path, equal):
    counts = _obs_counts(tiny_experiment)
    if not equal:
        counts[1] += 1
        counts[5] -= 1
    cfg = _benchmark(tiny_experiment, tmp_path,
                     {"default": {"demand": {"method": "table", "counts": counts}}}, runs=1)
    res = run_benchmark(cfg)
    assert any("true amounts given" in n for n in res.notes) is equal


def test_all_runs_of_a_method_failed(tiny_experiment, tmp_path, monkeypatch):
    from landuse_projector.benchmark_report import write_report

    original = registry.get_allocator("cars")

    def broken(cfg, ctx, bands, demand):
        if cfg.allocation.decay == 0.9:
            raise RuntimeError("boom")
        return original(cfg, ctx, bands, demand)

    monkeypatch.setitem(registry._ALLOCATORS, "cars", broken)
    cfg = _benchmark(tiny_experiment, tmp_path,
                     {"default": {}, "slow-decay": {"allocation": {"decay": 0.9}}}, runs=2)
    res = run_benchmark(cfg)
    st = res.stats["slow-decay"]
    assert (st.n_done, st.n_failed) == (0, 2)
    assert st.mean == {} and st.sd == {} and st.ci95 == {}
    c = res.comparisons[0]
    assert c.verdict == "insufficient runs"
    assert res.run_counts(c) == " (slow-decay n = 0/2)"
    write_report(res)
    md = (cfg.output / "REPORT.md").read_text(encoding="utf-8")
    row = next(line for line in md.splitlines() if line.startswith("| slow-decay |"))
    assert row.rstrip(" |").endswith("n/a")
    assert "**insufficient runs** (slow-decay n = 0/2)" in md
