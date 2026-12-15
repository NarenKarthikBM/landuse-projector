from dataclasses import fields
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from landuse_projector.allocate.cars import CARSParams
from landuse_projector.config import (
    CARSConfig,
    DemandFromMap,
    DemandTable,
    ExperimentConfig,
    LEASConfig,
    PluginPotentialConfig,
    PrecomputedPotentialConfig,
)
from landuse_projector.potential.leas import LEASParams

B2 = """
classes: {1: Cropland, 2: Forest, 3: Grassland, 4: Water, 5: Built-up}
calibration: {t0: data/lulc_2000.tif, t1: data/lulc_2010.tif}
potential: {method: leas, drivers: data/drivers, n_trees: 20, sample_rate: 0.01, mtry: 16, threads: 8}
demand: {method: table, counts: {1: 428930, 2: 134597, 3: 33912, 4: 13877, 5: 28684}}
allocation:
  method: cars
  start: data/lulc_2010.tif
  restrict: data/restriction.tif
  neighborhood: 3
  decay: 0.5
  expansion_coef: 0.1
  seed_fraction: 0.0001
  neighbor_weights: [1.0, 0.62, 0.26, 0.06, 0.52]
  transition_matrix: [[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,0],[0,0,0,0,1]]
validate: {observed: data/lulc_2020_observed.tif}
seed: 7
output: out/b2
"""


def _write(tmp_path, text=B2, name="b2.yaml"):
    p = tmp_path / "cfg" / name
    p.parent.mkdir(exist_ok=True)
    p.write_text(text)
    return p


def _b2_dict():
    return yaml.safe_load(B2)


def _load_dict(tmp_path, d):
    return ExperimentConfig.from_yaml(_write(tmp_path, yaml.safe_dump(d)))


def test_b2_loads_and_maps_to_params(tmp_path):
    c = ExperimentConfig.from_yaml(_write(tmp_path))
    lp = c.potential.to_params(seed=1, n_drivers=16)
    assert (lp.n_trees, lp.sample_rate, lp.mtry, lp.threads) == (20, 0.01, 16, 8)
    assert lp.seed == 1
    cp = c.allocation.to_params(demand=[[428930, 134597, 33912, 13877, 28684]], seed=1)
    assert cp.patch_decay == 0.5 and cp.transition_matrix[3] == [1, 1, 1, 1, 0]
    assert cp.expansion_coef == 0.1 and cp.seed_fraction == 0.0001
    assert cp.neighborhood_weights == [1.0, 0.62, 0.26, 0.06, 0.52]
    assert cp.demand == [[428930, 134597, 33912, 13877, 28684]] and cp.seed == 1
    assert (cp.dev_type, cp.dev_weight) == (0, 0.0)
    assert isinstance(c.demand, DemandTable)
    assert c.seed == 7 and c.runs == 1 and c.replicate_potential is True


def test_mtry_none_means_number_of_drivers():
    lp = LEASConfig(method="leas", drivers=Path("/d")).to_params(seed=3, n_drivers=11)
    assert lp.mtry == 11 and lp.seed == 3


def test_zone_maps_to_dev_type_and_weight(tmp_path):
    d = _b2_dict()
    d["allocation"]["zone"] = {"class_code": 5, "weight": 0.3}
    c = _load_dict(tmp_path, d)
    cp = c.allocation.to_params(demand=[[1, 1, 1, 1, 1]], seed=0)
    assert (cp.dev_type, cp.dev_weight) == (5, 0.3)


def test_relative_paths_resolve_against_yaml_dir(tmp_path, monkeypatch):
    p = _write(tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    c = ExperimentConfig.from_yaml(p)
    assert c.calibration.t0 == tmp_path / "cfg" / "data" / "lulc_2000.tif"
    assert c.output == tmp_path / "cfg" / "out" / "b2"
    assert c.potential.drivers == tmp_path / "cfg" / "data" / "drivers"
    assert c.allocation.restrict == tmp_path / "cfg" / "data" / "restriction.tif"
    assert c.validate_.observed == tmp_path / "cfg" / "data" / "lulc_2020_observed.tif"


def test_absolute_paths_kept_and_python_build_does_not_resolve(tmp_path):
    d = _b2_dict()
    d["calibration"]["t0"] = str(tmp_path / "elsewhere" / "a.tif")
    c = _load_dict(tmp_path, d)
    assert c.calibration.t0 == tmp_path / "elsewhere" / "a.tif"
    lc = LEASConfig(method="leas", drivers=Path("rel/drivers"))
    assert lc.drivers == Path("rel/drivers")


def test_future_drivers_and_precomputed_bands_resolve(tmp_path):
    d = _b2_dict()
    d["potential"]["future_drivers"] = {"roads.tif": "future/roads.tif"}
    c = _load_dict(tmp_path, d)
    assert c.potential.future_drivers == {"roads.tif": tmp_path / "cfg" / "future" / "roads.tif"}
    d["potential"] = {"method": "precomputed", "bands": [f"p/b{k}.tif" for k in range(1, 6)]}
    c = _load_dict(tmp_path, d)
    assert isinstance(c.potential, PrecomputedPotentialConfig)
    assert c.potential.bands[0] == tmp_path / "cfg" / "p" / "b1.tif"


def test_demand_from_map(tmp_path):
    d = _b2_dict()
    d["demand"] = {"method": "from_map", "map": "data/lulc_2020.tif"}
    c = _load_dict(tmp_path, d)
    assert isinstance(c.demand, DemandFromMap)
    assert c.demand.map == tmp_path / "cfg" / "data" / "lulc_2020.tif"


def test_rejects_gapped_classes_and_bad_matrix(tmp_path):
    d = _b2_dict()
    d["classes"] = {1: "a", 2: "b", 4: "d"}
    with pytest.raises(ValidationError, match=r"3"):
        _load_dict(tmp_path, d)
    d = _b2_dict()
    d["allocation"]["transition_matrix"] = d["allocation"]["transition_matrix"][:4]
    with pytest.raises(ValidationError, match="transition_matrix"):
        _load_dict(tmp_path, d)
    d = _b2_dict()
    d["allocation"]["transition_matrix"][0][0] = 2
    with pytest.raises(ValidationError, match="0 or 1"):
        _load_dict(tmp_path, d)


def test_rejects_size_mismatches(tmp_path):
    d = _b2_dict()
    d["allocation"]["neighbor_weights"] = [1.0, 0.5, 0.5, 0.5]
    with pytest.raises(ValidationError, match="neighbor_weights"):
        _load_dict(tmp_path, d)
    d = _b2_dict()
    del d["demand"]["counts"][5]
    with pytest.raises(ValidationError, match="missing"):
        _load_dict(tmp_path, d)
    d = _b2_dict()
    d["potential"] = {"method": "precomputed", "bands": ["a.tif"]}
    with pytest.raises(ValidationError, match="bands"):
        _load_dict(tmp_path, d)
    d = _b2_dict()
    d["allocation"]["zone"] = {"class_code": 9, "weight": 0.3}
    with pytest.raises(ValidationError, match="class_code"):
        _load_dict(tmp_path, d)


def test_rejects_runs_below_one(tmp_path):
    d = _b2_dict()
    d["runs"] = 0
    with pytest.raises(ValidationError, match="runs"):
        _load_dict(tmp_path, d)


def test_rejects_unknown_key(tmp_path):
    with pytest.raises(ValidationError, match="decy"):
        ExperimentConfig.from_yaml(_write(tmp_path, B2.replace("decay: 0.5", "decy: 0.5")))
    with pytest.raises(ValidationError, match="colour"):
        ExperimentConfig.from_yaml(_write(tmp_path, B2 + "colour: red\n"))


def test_defaults_come_from_params_dataclasses():
    assert LEASConfig(method="leas", drivers=Path("d")).n_trees == LEASParams().n_trees
    lp = {f.name: f.default for f in fields(LEASParams)}
    lc = LEASConfig(method="leas", drivers=Path("d"))
    for name in ("n_trees", "sample_rate", "threads", "high_precision"):
        assert getattr(lc, name) == lp[name]
    assert lc.mtry is None
    cp = {f.name: f.default for f in fields(CARSParams)}
    cc = CARSConfig(method="cars", start=Path("s.tif"), neighbor_weights=[1.0], transition_matrix=[[1]])
    assert (cc.neighborhood, cc.decay, cc.expansion_coef, cc.seed_fraction, cc.threads) == (
        cp["neighborhood"], cp["patch_decay"], cp["expansion_coef"], cp["seed_fraction"], cp["threads"])


def test_plugin_potential_collects_options(tmp_path):
    d = _b2_dict()
    d["potential"] = {"method": "xgb", "foo": 1, "depth": [3, 4]}
    c = _load_dict(tmp_path, d)
    assert isinstance(c.potential, PluginPotentialConfig)
    assert c.potential.method == "xgb" and c.potential.options == {"foo": 1, "depth": [3, 4]}
    out = c.to_yaml(tmp_path / "rt" / "x.yaml")
    assert yaml.safe_load(out.read_text())["potential"] == {"method": "xgb", "foo": 1, "depth": [3, 4]}
    assert ExperimentConfig.from_yaml(out) == c
    assert PluginPotentialConfig(method="xgb", options={"a": 1}).options == {"a": 1}


def test_yaml_round_trip(tmp_path):
    c = ExperimentConfig.from_yaml(_write(tmp_path))
    out = c.to_yaml(tmp_path / "cfg" / "copy.yaml")
    assert out == tmp_path / "cfg" / "copy.yaml"
    raw = yaml.safe_load(out.read_text())
    assert raw["calibration"]["t0"] == "data/lulc_2000.tif"   # relative to the target's folder
    assert "validate_" not in raw and raw["validate"]["observed"] == "data/lulc_2020_observed.tif"
    assert ExperimentConfig.from_yaml(out) == c
    # A target in another folder keeps the paths absolute and still round-trips.
    other = c.to_yaml(tmp_path / "elsewhere" / "copy.yaml")
    assert Path(yaml.safe_load(other.read_text())["calibration"]["t0"]).is_absolute()
    assert ExperimentConfig.from_yaml(other) == c


def test_rejects_negative_seed(tmp_path):
    d = _b2_dict()
    d["seed"] = -1
    with pytest.raises(ValidationError, match="seed"):
        _load_dict(tmp_path, d)


@pytest.mark.parametrize("n", [1, 0, -3])
def test_rejects_neighborhood_below_3_at_load(tmp_path, n):
    d = _b2_dict()
    d["allocation"]["neighborhood"] = n
    with pytest.raises(ValidationError, match="neighborhood"):
        _load_dict(tmp_path, d)


def test_even_neighborhood_still_becomes_next_odd(tmp_path):
    d = _b2_dict()
    d["allocation"]["neighborhood"] = 4
    c = _load_dict(tmp_path, d)
    assert c.allocation.to_params(demand=[[1] * 5], seed=0).neighborhood == 5


# ---------------------------------------------------------------- with_changes (I3)

def test_with_changes_validates(tmp_path):
    c = ExperimentConfig.from_yaml(_write(tmp_path))
    with pytest.raises(ValidationError, match="runs"):
        c.with_changes({"runs": 0})
    assert c.with_changes({"runs": 3}).runs == 3 and c.runs == 1


def test_with_changes_merges_nested_and_keeps_config_dir(tmp_path):
    c = ExperimentConfig.from_yaml(_write(tmp_path))
    d = c.with_changes({"allocation": {"decay": 0.9}})
    assert d.allocation.decay == 0.9
    assert d.allocation.model_dump(exclude={"decay"}) == c.allocation.model_dump(exclude={"decay"})
    assert d.config_dir == c.config_dir == tmp_path / "cfg"
    # lists replace
    e = c.with_changes({"allocation": {"neighbor_weights": [1.0, 1.0, 1.0, 1.0, 1.0]}})
    assert e.allocation.neighbor_weights == [1.0] * 5


def test_with_changes_method_change_replaces_section(tmp_path):
    c = ExperimentConfig.from_yaml(_write(tmp_path))
    d = c.with_changes({"potential": {"method": "precomputed",
                                      "bands": [f"p/b{k}.tif" for k in range(1, 6)]}})
    assert isinstance(d.potential, PrecomputedPotentialConfig)
    assert d.potential.bands[0] == tmp_path / "cfg" / "p" / "b1.tif"   # resolved against config_dir
    assert d.calibration == c.calibration


def test_with_changes_python_built_config_keeps_paths_as_given(tmp_path):
    c = ExperimentConfig.model_validate(_b2_dict())
    d = c.with_changes({"output": "elsewhere"})
    assert d.output == Path("elsewhere") and d.config_dir is None


def test_cars_config_from_cars_tmp(tmp_path):
    from carsfmt import write_cars_tmp
    p = CARSParams(neighborhood=5, patch_decay=0.7, expansion_coef=0.02, seed_fraction=0.001, threads=4,
                   neighborhood_weights=[1.0, 0.5, 0.25], transition_matrix=[[1, 1, 0], [0, 1, 1], [1, 1, 1]],
                   demand=[[10, 20, 30]], dev_type=2, dev_weight=0.4)
    tmp = write_cars_tmp(tmp_path / "CARSparameters.tmp", start_path="/d/start.tif",
                         potential_paths=[f"/d/p_band_{k}.tif" for k in (1, 2, 3)], out_path="/o/sim.tif",
                         constraint_path="", params=p)
    cfg, info = CARSConfig.from_cars_tmp(tmp)
    assert cfg.start == Path("/d/start.tif") and cfg.restrict is None
    assert cfg.zone is not None and (cfg.zone.class_code, cfg.zone.weight) == (2, 0.4)
    assert cfg.to_params(demand=info["demand"], seed=0) == p
    assert info["demand"] == [[10, 20, 30]]
    assert [q.name for q in info["potential_paths"]] == ["p_band_1.tif", "p_band_2.tif", "p_band_3.tif"]
    assert isinstance(info["warnings"], list)


def test_rescale_defaults_none_and_validates(tmp_path):
    d = _b2_dict()
    assert _load_dict(tmp_path, d).potential.rescale == "none"
    d["potential"]["rescale"] = "rank"
    assert _load_dict(tmp_path, d).potential.rescale == "rank"
    d["potential"] = {"method": "precomputed", "bands": [f"p/b{k}.tif" for k in range(1, 6)],
                      "rescale": "quantile"}
    assert _load_dict(tmp_path, d).potential.rescale == "quantile"
    d["potential"]["rescale"] = "zscore"
    with pytest.raises(ValidationError):
        _load_dict(tmp_path, d)


def test_neighbourhood_drivers_config(tmp_path):
    d = _b2_dict()
    assert _load_dict(tmp_path, d).potential.neighbourhood_drivers is None
    d["potential"]["neighbourhood_drivers"] = {"radii_m": [100, 300]}
    assert _load_dict(tmp_path, d).potential.neighbourhood_drivers.radii_m == [100, 300]
    for bad in ([], [0]):
        d["potential"]["neighbourhood_drivers"] = {"radii_m": bad}
        with pytest.raises(ValidationError):
            _load_dict(tmp_path, d)


def test_gbm_config(tmp_path):
    from landuse_projector.config import GBMConfig, LEASConfig
    d = _b2_dict()
    d["potential"] = {"method": "gbm", "drivers": "data/drivers"}
    cfg = _load_dict(tmp_path, d)
    pot = cfg.potential
    assert isinstance(pot, GBMConfig) and isinstance(pot, LEASConfig)
    assert pot.n_trees == 100 and pot.learning_rate == 0.1 and pot.max_leaf_nodes == 31
    p = pot.to_params(seed=1, n_drivers=3)
    assert (p.model, p.learning_rate, p.max_leaf_nodes, p.n_trees) == ("gbm", 0.1, 31, 100)
    out = cfg.to_yaml(tmp_path / "rt.yaml")
    assert ExperimentConfig.from_yaml(out).potential == pot
    for bad in ({"learning_rate": 0}, {"max_leaf_nodes": 1}):
        d["potential"] = {"method": "gbm", "drivers": "data/drivers", **bad}
        with pytest.raises(ValidationError):
            _load_dict(tmp_path, d)


# ---------------------------------------------------------------- calibration.periods (Plan E T3)

def test_periods_parse_and_roundtrip(tmp_path):
    d = _b2_dict()
    d["calibration"]["periods"] = [
        {"t0": "data/lulc_2000.tif", "t1": "data/lulc_2005.tif"},
        {"t0": "data/lulc_2005.tif", "t1": "data/lulc_2010.tif", "weight": 2.5},
    ]
    c = _load_dict(tmp_path, d)
    base = tmp_path / "cfg"
    ps = c.calibration.periods
    assert [(p.t0, p.t1, p.weight) for p in ps] == [
        (base / "data/lulc_2000.tif", base / "data/lulc_2005.tif", 1.0),
        (base / "data/lulc_2005.tif", base / "data/lulc_2010.tif", 2.5)]
    out = c.to_yaml(base / "copy.yaml")
    raw = yaml.safe_load(out.read_text())
    assert raw["calibration"]["periods"][1] == {"t0": "data/lulc_2005.tif",
                                                "t1": "data/lulc_2010.tif", "weight": 2.5}
    assert ExperimentConfig.from_yaml(out) == c
    assert _load_dict(tmp_path, _b2_dict()).calibration.periods is None


@pytest.mark.parametrize("periods", [[], [{"t0": "a.tif", "t1": "b.tif", "weight": 0}],
                                     [{"t0": "a.tif", "t1": "b.tif", "weight": -1}]])
def test_periods_rejects_empty_and_bad_weight(tmp_path, periods):
    d = _b2_dict()
    d["calibration"]["periods"] = periods
    with pytest.raises(ValidationError):
        _load_dict(tmp_path, d)


@pytest.mark.parametrize("change", [
    {"input": "lulc"},
    {"per_transition": True},
    {"neighbourhood_drivers": {"radii_m": [300]}},
])
def test_periods_refused_with_lulc_pairs_nbhd(tmp_path, change):
    d = _b2_dict()
    d["calibration"]["periods"] = [{"t0": "data/lulc_2000.tif", "t1": "data/lulc_2010.tif"}]
    d["potential"].update(change)
    with pytest.raises(ValidationError, match="not supported with calibration.periods yet"):
        _load_dict(tmp_path, d)


@pytest.mark.parametrize("potential", [
    {"method": "precomputed", "bands": [f"b{k}.tif" for k in range(1, 6)]},
    {"method": "someplugin", "x": 1},
])
def test_periods_refused_with_non_leas_potential(tmp_path, potential):
    d = _b2_dict()
    d["calibration"]["periods"] = [{"t0": "data/lulc_2000.tif", "t1": "data/lulc_2010.tif"}]
    d["potential"] = potential
    with pytest.raises(ValidationError, match="not supported with calibration.periods yet"):
        _load_dict(tmp_path, d)


def test_periods_allowed_with_gbm(tmp_path):
    d = _b2_dict()
    d["calibration"]["periods"] = [{"t0": "data/lulc_2000.tif", "t1": "data/lulc_2010.tif"}]
    d["potential"]["method"] = "gbm"
    assert len(_load_dict(tmp_path, d).calibration.periods) == 1


def test_cars_direction_rule(tmp_path):
    from landuse_projector.config import CARSConfig
    base = {"method": "cars", "start": "s.tif", "neighbor_weights": [1, 1],
            "transition_matrix": [[1, 1], [1, 1]]}
    assert CARSConfig.model_validate(base).to_params([[1, 1]], 0).iterations_of_freedom == 1
    always = CARSConfig.model_validate({**base, "direction_rule": "always"})
    assert always.to_params([[1, 1]], 0).iterations_of_freedom >= 10**9
    with pytest.raises(ValueError):
        CARSConfig.model_validate({**base, "direction_rule": "sometimes"})


def test_cars_met_class_rule(tmp_path):
    from landuse_projector.config import CARSConfig
    base = {"method": "cars", "start": "s.tif", "neighbor_weights": [1, 1],
            "transition_matrix": [[1, 1], [1, 1]]}
    assert CARSConfig.model_validate(base).to_params([[1, 1]], 0).trade is False
    trade = CARSConfig.model_validate({**base, "met_class_rule": "trade"})
    assert trade.to_params([[1, 1]], 0).trade is True
    with pytest.raises(ValueError):
        CARSConfig.model_validate({**base, "met_class_rule": "swap"})
