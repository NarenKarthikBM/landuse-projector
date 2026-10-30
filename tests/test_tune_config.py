import os
import sys

import pytest
import yaml

from landuse_projector import ExperimentConfig
from landuse_projector.tune.config import TuneConfig
from landuse_projector.tune.objective import TunePeriod
from landuse_projector.tune.space import Param


def _write(tmp_path, exp, maps, **over):
    """A tune YAML in ``tmp_path``: period t0,t1,t2 and holdout t3 unless overridden."""
    data = {"experiment": str(exp), "period": {"t0": str(maps[0]), "t1": str(maps[1]),
                                               "target": str(maps[2])},
            "holdout": str(maps[3]), "output": str(tmp_path / "tune_out")}
    data.update(over)
    path = tmp_path / "tune.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_loads_with_defaults(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    cfg = TuneConfig.from_yaml(_write(tmp_path, exp, maps))
    assert (cfg.repeats, cfg.n_random, cfg.n_local, cfg.top_k) == (5, 40, 20, 5)
    assert cfg.shape_weight == 0.05 and cfg.tune_potential is False
    assert cfg.churn_weight == 0.01
    assert cfg.search == "random" and cfg.seed == 0 and cfg.keep_maps is False
    assert cfg.space is None
    assert cfg.tune_period() == TunePeriod(maps[0], maps[1], maps[2])
    keys = [p.key for p in cfg.space_params(5)]
    assert keys[:4] == ["allocation.decay", "allocation.expansion_coef",
                        "allocation.seed_fraction", "allocation.neighborhood"]
    assert len(keys) == 9


def test_holdout_as_target_refused(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    path = _write(tmp_path, exp, maps, holdout=str(maps[2]))
    with pytest.raises(ValueError, match=r"holdout .* is also a tuning map \(period.target\)"):
        TuneConfig.from_yaml(path)


def test_holdout_as_t1_refused(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    path = _write(tmp_path, exp, maps, holdout=str(maps[1]))
    with pytest.raises(ValueError, match=r"period.t1") as e:
        TuneConfig.from_yaml(path)
    assert "must not read the holdout" in str(e.value)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_holdout_reuse_through_symlink_refused(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    link = tmp_path / "target_link.tif"
    os.symlink(maps[3], link)
    path = _write(tmp_path, exp, maps, period={"t0": str(maps[0]), "t1": str(maps[1]),
                                               "target": str(link)})
    with pytest.raises(ValueError, match=r"period.target"):
        TuneConfig.from_yaml(path)


def test_custom_space_parsed(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    space = [{"path": "allocation.decay", "kind": "float", "low": 0.2, "high": 0.8},
             {"path": "allocation.neighbor_weights", "kind": "float", "low": 0.0, "high": 1.0,
              "index": 2},
             {"path": "allocation.neighborhood", "kind": "choice", "choices": [3, 5]}]
    cfg = TuneConfig.from_yaml(_write(tmp_path, exp, maps, space=space))
    assert cfg.space_params(5) == [
        Param("allocation.decay", "float", 0.2, 0.8),
        Param("allocation.neighbor_weights", "float", 0.0, 1.0, index=2),
        Param("allocation.neighborhood", "choice", choices=(3, 5))]


def test_unknown_path_refused(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    space = [{"path": "allocation.nonsense", "kind": "float", "low": 0.0, "high": 1.0}]
    with pytest.raises(ValueError, match="allocation.nonsense"):
        TuneConfig.from_yaml(_write(tmp_path, exp, maps, space=space))


def test_weights_length_mismatch_refused(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    space = [{"path": "allocation.neighbor_weights", "kind": "float", "low": 0.0, "high": 1.0,
              "index": 7}]
    with pytest.raises(ValueError, match=r"allocation.neighbor_weights\[7\]"):
        TuneConfig.from_yaml(_write(tmp_path, exp, maps, space=space))


def test_all_problems_reported_together(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    space = [{"path": "allocation.nonsense", "kind": "float", "low": 0.0, "high": 1.0},
             {"path": "allocation.neighbor_weights", "kind": "float", "low": 0.0, "high": 1.0,
              "index": 7}]
    path = _write(tmp_path, exp, maps, holdout=str(maps[2]), space=space)
    with pytest.raises(ValueError) as e:
        TuneConfig.from_yaml(path)
    msg = str(e.value)
    assert "period.target" in msg and "allocation.nonsense" in msg and "[7]" in msg


def test_holdout_used_by_trial_experiment_refused(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    # An experiment whose allocation restriction is the holdout: the trial config keeps it.
    cfg = ExperimentConfig.from_yaml(exp).with_changes({"allocation": {"restrict": str(maps[3])}})
    exp2 = tmp_path / "exp2.yaml"
    cfg.to_yaml(exp2)
    with pytest.raises(ValueError, match="allocation.restrict"):
        TuneConfig.from_yaml(_write(tmp_path, exp2, maps))


def test_invalid_param_spec_refused(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    space = [{"path": "allocation.decay", "kind": "float"}]
    with pytest.raises(ValueError, match="low"):
        TuneConfig.from_yaml(_write(tmp_path, exp, maps, space=space))


def test_relative_paths_resolve_against_yaml(tiny_four_maps, tmp_path):
    exp, maps = tiny_four_maps
    sub = tmp_path / "conf"
    sub.mkdir()
    rel = lambda p: os.path.relpath(p, sub)  # noqa: E731
    data = {"experiment": rel(exp), "holdout": rel(maps[3]), "output": "out",
            "period": {"t0": rel(maps[0]), "t1": rel(maps[1]), "target": rel(maps[2])}}
    (sub / "tune.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    cwd = os.getcwd()
    os.chdir(tmp_path.parent)          # not the YAML folder
    try:
        cfg = TuneConfig.from_yaml(sub / "tune.yaml")
    finally:
        os.chdir(cwd)
    assert cfg.output == sub / "out"
    assert cfg.experiment == sub / rel(exp)
    assert os.path.samefile(cfg.period.target, maps[2])
    assert os.path.samefile(cfg.holdout, maps[3])
