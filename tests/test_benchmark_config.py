import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from landuse_projector.benchmark import (
    BenchmarkConfig,
    MethodSpec,
    build_method_config,
    check_holdout,
)
from landuse_projector.config import ExperimentConfig


def _holdout_free(cfg: ExperimentConfig) -> ExperimentConfig:
    """The tiny experiment with demand given as a table, so the holdout is not used for demand."""
    return cfg.with_changes({"demand": {"method": "table",
                                        "counts": {1: 180, 2: 180, 3: 180, 4: 180, 5: 180}}})


def test_holdout_reuse_rejected(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    with pytest.raises(ValueError, match="calibration.t1"):
        check_holdout(cfg, cfg.calibration.t1)


@pytest.mark.parametrize("field", ["calibration.t0", "allocation.restrict", "potential.drivers",
                                   "future_drivers"])
def test_holdout_reuse_rejected_other_fields(tiny_experiment, field):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    data = tiny_experiment.parent / "data"
    holdout = {"calibration.t0": data / "lulc_t0.tif",
               "allocation.restrict": data / "restriction.tif",
               "potential.drivers": data / "drivers" / "slope.tif",
               "future_drivers": data / "lulc_obs.tif"}[field]
    if field == "future_drivers":
        cfg = cfg.with_changes({"potential": {"future_drivers": {"slope.tif": str(holdout)}}})
    with pytest.raises(ValueError, match=field):
        check_holdout(cfg, holdout)


def test_holdout_reuse_rejected_precomputed_band(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    data = tiny_experiment.parent / "data"
    band = data / "drivers" / "slope.tif"
    cfg = cfg.with_changes({"potential": {"method": "precomputed", "bands": [str(band)] * 5}})
    with pytest.raises(ValueError, match="potential.bands"):
        check_holdout(cfg, band)


def test_holdout_reuse_detected_through_symlink(tiny_experiment, tmp_path):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    link = tmp_path / "holdout_link.tif"
    os.symlink(cfg.calibration.t1, link)
    with pytest.raises(ValueError, match="calibration.t1"):
        check_holdout(cfg, link)


def test_holdout_missing_file_compared_by_path(tiny_experiment):
    cfg = _holdout_free(ExperimentConfig.from_yaml(tiny_experiment))
    assert check_holdout(cfg, tiny_experiment.parent / "nowhere.tif") == []
    with pytest.raises(ValueError, match="calibration.t1"):
        check_holdout(cfg, tiny_experiment.parent / "data" / ".." / "data" / "lulc_t1.tif")


def test_demand_from_holdout_noted(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    holdout = tiny_experiment.parent / "data" / "lulc_obs.tif"
    assert check_holdout(cfg, holdout) == ["quantity taken from the holdout (true amounts given)"]
    assert check_holdout(_holdout_free(cfg), holdout) == []


def test_demand_table_equal_to_holdout_noted(tiny_experiment):
    from landuse_projector.io.raster import read_raster

    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    holdout = tiny_experiment.parent / "data" / "lulc_obs.tif"
    obs = read_raster(holdout).data
    counts = {k: int((obs == k).sum()) for k in range(1, 6)}
    same = cfg.with_changes({"demand": {"method": "table", "counts": counts}})
    assert check_holdout(same, holdout) == ["quantity taken from the holdout (true amounts given)"]
    counts[1] += 1
    other = cfg.with_changes({"demand": {"method": "table", "counts": counts}})
    assert check_holdout(other, holdout) == []


def test_method_names_accepted(tmp_path):
    p = _write(tmp_path / "b.yaml", "experiment: e.yaml\nholdout: h.tif\noutput: o\n"
                                    "methods: {default.v2: {}, slow_decay-1: {}}\n")
    assert list(BenchmarkConfig.from_yaml(p).methods) == ["default.v2", "slow_decay-1"]


def test_plugin_potential_skipped(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    cfg = _holdout_free(cfg.with_changes({"potential": {"method": "my_plugin", "x": 1}}))
    assert check_holdout(cfg, tiny_experiment.parent / "data" / "lulc_obs.tif") == []


def test_overrides_deep_merge(tiny_experiment, tmp_path):
    base = ExperimentConfig.from_yaml(tiny_experiment)
    holdout = tiny_experiment.parent / "data" / "lulc_obs.tif"
    cfg = build_method_config(base, MethodSpec("slow", {"allocation": {"decay": 0.9}}), holdout,
                              12, tmp_path / "bench")
    assert cfg.allocation.decay == 0.9
    assert cfg.allocation.model_dump(exclude={"decay"}) == base.allocation.model_dump(exclude={"decay"})
    assert cfg.validate_.observed == holdout
    assert cfg.validate_.kappa_sampling == base.validate_.kappa_sampling
    assert cfg.runs == 12 and cfg.output == tmp_path / "bench" / "slow"
    assert cfg.config_dir == base.config_dir
    assert base.allocation.decay == 0.5 and base.runs == 2       # base untouched


def test_overrides_method_change_replaces_section(tiny_experiment, tmp_path):
    base = ExperimentConfig.from_yaml(tiny_experiment)
    spec = MethodSpec("mine", {"potential": {"method": "my_plugin", "depth": 3}})
    cfg = build_method_config(base, spec, base.validate_.observed, 1, tmp_path)
    assert cfg.potential.method == "my_plugin" and cfg.potential.options == {"depth": 3}


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_benchmark_config_from_yaml_defaults(tmp_path):
    p = _write(tmp_path / "bench" / "b.yaml",
               "experiment: ../exp.yaml\nholdout: data/obs.tif\noutput: out\n")
    b = BenchmarkConfig.from_yaml(p)
    base = p.absolute().parent
    assert b.experiment == base / "../exp.yaml"
    assert b.holdout == base / "data/obs.tif" and b.output == base / "out"
    assert b.methods == {"default": {}} and b.reference == "default"
    assert b.runs == 30 and b.resolutions == [1, 3, 10] and b.floor_maps is None and b.seed == 0
    assert b.method_specs() == [MethodSpec("default", {})]


def test_benchmark_config_full(tmp_path):
    absdir = Path(tmp_path.anchor) / "abs"                      # absolute on every OS
    p = _write(tmp_path / "b.yaml", """
experiment: ABS/exp.yaml
holdout: obs.tif
methods:
  fast: {allocation: {decay: 0.9}}
  default: {}
runs: 100
resolutions: [1, 5]
floor_maps: [a.tif, ABS/b.tif]
seed: 4
output: out
""".replace("ABS", absdir.as_posix()))
    b = BenchmarkConfig.from_yaml(p)
    assert b.reference == "fast"                                   # first method
    assert b.floor_maps == [tmp_path / "a.tif", absdir / "b.tif"]
    assert b.experiment == absdir / "exp.yaml"
    assert [s.name for s in b.method_specs()] == ["fast", "default"]


@pytest.mark.parametrize("extra", ["runs: 0", "runs: 101", "resolutions: [0]", "resolutions: []",
                                   "reference: nope", "methods: {}", "bogus: 1",
                                   "methods: {a/b: {}}", "methods: {'no-change': {}}",
                                   "methods: {'..': {}}", "methods: {'': {}}"])
def test_benchmark_config_rejects(tmp_path, extra):
    p = _write(tmp_path / "b.yaml", f"experiment: e.yaml\nholdout: h.tif\noutput: o\n{extra}\n")
    with pytest.raises(ValidationError):
        BenchmarkConfig.from_yaml(p)


def test_plus_sign_allowed_in_method_name(tiny_experiment, tmp_path):
    cfg = BenchmarkConfig(experiment=tiny_experiment, holdout=tmp_path / "h.tif",
                          methods={"default": {}, "default+nbhd": {}}, output=tmp_path / "b")
    assert list(cfg.methods) == ["default", "default+nbhd"]
    with pytest.raises(ValueError, match="'\\+'"):
        BenchmarkConfig(experiment=tiny_experiment, holdout=tmp_path / "h.tif",
                        methods={"a/b": {}}, output=tmp_path / "b")


def test_holdout_as_gbm_driver_refused(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    data = tiny_experiment.parent / "data"
    cfg = cfg.with_changes({"potential": {"method": "gbm", "drivers": str(data / "drivers")}})
    with pytest.raises(ValueError, match="potential.drivers"):
        check_holdout(cfg, data / "drivers" / "slope.tif")


@pytest.mark.parametrize("which", ["t0", "t1"])
def test_holdout_as_period_map_refused(tiny_four_maps, which):
    exp, (t0, t1, t2, t3) = tiny_four_maps
    cfg = ExperimentConfig.from_yaml(exp)
    cfg = cfg.with_changes({"calibration": {"periods": [
        {"t0": str(t0), "t1": str(t1)}, {"t0": str(t2), "t1": str(t3), "weight": 2}]}})
    holdout = t2 if which == "t0" else t3
    with pytest.raises(ValueError, match=rf"calibration\.periods\[2\]\.{which}"):
        check_holdout(cfg, holdout)
