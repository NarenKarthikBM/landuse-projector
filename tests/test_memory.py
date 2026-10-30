"""Memory plan and the large-raster paths: exact where promised, statistically equivalent for CARS."""
import json

import numpy as np
import pytest
import yaml
from scipy import ndimage

import landuse_projector.io.raster as raster_mod
from landuse_projector import Experiment, ExperimentConfig
from landuse_projector.allocate.cars import CARSParams, run_cars
from landuse_projector.evaluate.blockwise import (
    class_codes,
    kappa_files,
    score_run_files,
    transition_counts_files,
)
from landuse_projector.evaluate.kappa import kappa_arrays
from landuse_projector.evaluate.scorecard import score_run
from landuse_projector.evaluate.transitions import transition_counts
from landuse_projector.io.raster import read_raster
from landuse_projector.memory import GB, plan_memory
from landuse_projector.potential.leas import LEASParams, run_leas
from landuse_projector.prep.convert import convert_to_uchar
from landuse_projector.prep.expansion import land_expansion
from landuse_projector.rng import make_stream


@pytest.fixture
def tiny_strips(monkeypatch):
    """Strips of a few rows, so every block-by-block path crosses many strip boundaries."""
    monkeypatch.setattr(raster_mod, "STRIP_CELLS", 300)


def _edit(path, fn):
    d = yaml.safe_load(path.read_text())
    fn(d)
    path.write_text(yaml.safe_dump(d))
    return path


def _class_map(seed, h, w, cuts=(0.3, 0.6, 0.85), nodata_share=0.01):
    rng = np.random.default_rng(seed)
    b = ndimage.gaussian_filter(rng.normal(size=(h, w)), 3)
    m = np.digitize(b, np.quantile(b, cuts)).astype(np.uint8) + 1
    m[rng.random((h, w)) < nodata_share] = 255
    return m


# ---------------------------------------------------------------- plan

def test_plan_switches_each_stage_on_its_own(tiny_experiment):
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    roomy = plan_memory(cfg, budget=64 * GB)
    assert {s.path for s in roomy.stages.values()} == {"normal"}
    assert roomy.problems == []
    # A budget between the CARS and LEAS estimates: LEAS goes large, CARS stays in memory.
    cars, leas = roomy.stages["cars"].normal_bytes, roomy.stages["leas"].normal_bytes
    assert cars < leas
    mid = plan_memory(cfg, budget=(cars + leas) // 2)
    assert mid.large("leas") and not mid.large("cars")
    assert any(line.startswith("leas: large path") for line in mid.lines())


def test_plan_mode_forces_every_stage(tiny_experiment):
    _edit(tiny_experiment, lambda d: d.update(memory={"mode": "large"}))
    plan = plan_memory(ExperimentConfig.from_yaml(tiny_experiment), budget=64 * GB)
    assert {s.path for s in plan.stages.values()} == {"large"}
    assert plan.stages["cars"].scratch_bytes > 0
    assert plan.record()["stages"]["leas"]["path"] == "large"


def test_plan_lowers_leas_threads_then_asks_for_a_lower_sample_rate(tiny_experiment):
    def big(d):
        d["potential"].update(threads=8, sample_rate=1.0, n_trees=200)
    _edit(tiny_experiment, big)
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    free = plan_memory(cfg, budget=64 * GB).stages["leas"]
    assert free.threads == 8
    # Enough for the training at one thread but not at eight.
    from landuse_projector.memory import leas_training_bytes
    cells = 900
    f1, p1 = leas_training_bytes(cells, 3, 5, 200, 1)
    f8, p8 = leas_training_bytes(cells, 3, 5, 200, 8)
    plan = plan_memory(cfg.with_changes({"memory": {"mode": "large"}}),
                       budget=int(f1 + p1 * cells + (f8 + p8 * cells - f1 - p1 * cells) / 2
                                  + 200 * 1024 ** 2))
    sp = plan.stages["leas"]
    assert 1 <= sp.threads < 8 and "lowered" in sp.note
    tight = plan_memory(cfg.with_changes({"memory": {"mode": "large"}}),
                        budget=int(f1 + 120 * 1024 ** 2))
    assert any("lower potential.sample_rate" in q or "too small" in q for q in tight.problems)


def test_plan_refuses_unsupported_features_and_short_scratch(tiny_experiment, monkeypatch):
    _edit(tiny_experiment, lambda d: d.update(memory={"mode": "large"}, snapshots={"every": 1}))
    plan = plan_memory(ExperimentConfig.from_yaml(tiny_experiment), budget=GB)
    assert any("snapshots" in q for q in plan.problems)
    import shutil
    from collections import namedtuple
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(1, 1, 10))
    plan = plan_memory(ExperimentConfig.from_yaml(tiny_experiment), budget=GB)
    assert any("scratch disk" in q for q in plan.problems)


def test_preflight_reports_memory_problems(tiny_experiment):
    _edit(tiny_experiment, lambda d: d.update(memory={"mode": "large"}, snapshots={"every": 1}))
    with pytest.raises(ValueError, match="snapshots"):
        Experiment.from_yaml(tiny_experiment).run()


# ---------------------------------------------------------------- exact large paths

@pytest.mark.parametrize("hp", [False, True])
@pytest.mark.parametrize("planned", [False, True])
def test_leas_large_equals_normal(make_tif, tmp_path, tiny_strips, hp, planned):
    rng = np.random.default_rng(0)
    h, w = 60, 45
    m = rng.integers(0, 4, (h, w)).astype(np.uint8)
    m[0, :5] = 255
    mp = make_tif("map.tif", m, nodata=255)
    for j in range(4):
        d = rng.normal(size=(h, w)).astype(np.float32)
        d[3, j] = -9999
        make_tif(f"d/x{j}.tif", d, nodata=-9999)
    future = None
    if planned:
        future = {"x1.tif": make_tif("f/x1.tif", rng.normal(size=(h, w)).astype(np.float32),
                                     nodata=-9999)}
    out = []
    for large in (False, True):
        p = LEASParams(n_trees=4, mtry=2, sample_rate=0.3, threads=2, seed=3, high_precision=hp)
        out.append(run_leas(mp, tmp_path / "d", tmp_path / f"o{large}", p, future=future,
                            large=large))
    a, b = out
    assert len(a.band_paths) == len(b.band_paths) and len(a.update_band_paths) == len(b.update_band_paths)
    for x, y in zip(a.band_paths + a.update_band_paths, b.band_paths + b.update_band_paths, strict=True):
        assert np.array_equal(read_raster(x).data, read_raster(y).data)
    assert a.log == b.log
    assert np.array_equal(a.contributions, b.contributions, equal_nan=True)
    assert np.array_equal(a.driver_min, b.driver_min) and np.array_equal(a.driver_max, b.driver_max)


def test_leas_large_pools_weighted_maps(make_tif, tmp_path, tiny_strips):
    rng = np.random.default_rng(5)
    h, w = 40, 30
    maps = [(make_tif(f"m{k}.tif", rng.integers(0, 3, (h, w)).astype(np.uint8), nodata=255), wt)
            for k, wt in ((1, 1.0), (2, 0.5))]
    for j in range(3):
        make_tif(f"d/x{j}.tif", rng.normal(size=(h, w)).astype(np.float32), nodata=-9999)
    res = [run_leas(maps, tmp_path / "d", tmp_path / f"o{lg}",
                    LEASParams(n_trees=3, mtry=2, sample_rate=0.4, seed=1), large=lg)
           for lg in (False, True)]
    for x, y in zip(res[0].band_paths, res[1].band_paths, strict=True):
        assert np.array_equal(read_raster(x).data, read_raster(y).data)


@pytest.mark.parametrize("h", [2, 3, 31])
def test_expansion_and_convert_large_equal_normal(make_tif, tmp_path, tiny_strips, h):
    rng = np.random.default_rng(h)
    maps = [rng.integers(1, 5, (h, 23)).astype(np.uint8) for _ in range(3)]
    maps[1][0, 0] = 255
    paths = [make_tif(f"m{k}.tif", m, nodata=255) for k, m in enumerate(maps)]
    for edge in (True, False):
        for count in (2, 3):
            a = land_expansion(paths[:count], tmp_path / f"a{edge}{count}" / "e.tif", edge)
            b = land_expansion(paths[:count], tmp_path / f"b{edge}{count}" / "e.tif", edge,
                               large=True)
            for x, y in zip(a, b, strict=True):
                assert np.array_equal(read_raster(x).data, read_raster(y).data)
            c = convert_to_uchar(a[0], tmp_path / f"c{edge}{count}")
            d = convert_to_uchar(a[0], tmp_path / f"d{edge}{count}", large=True)
            assert np.array_equal(read_raster(c).data, read_raster(d).data)


def test_blockwise_scorecard_equals_in_memory(make_tif, tiny_strips):
    h, w = 61, 47
    i, t, s = (_class_map(k, h, w) for k in (1, 2, 3))
    pi, pt, ps = (make_tif(f"{k}.tif", a, nodata=255) for k, a in (("i", i), ("t", t), ("s", s)))
    a = score_run(i, t, s, 4, 255, 900.0, (1, 3, 10))
    b = score_run_files(pi, pt, ps, 4, 255, 900.0, (1, 3, 10))
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), k
    k1 = kappa_arrays(s, t, 255, 4, "sampled", 0.3, make_stream("pcg64", 4))
    k2 = kappa_files(ps, pt, 255, 4, "sampled", 0.3, make_stream("pcg64", 4))
    assert np.array_equal(k1.matrix, k2.matrix) and k1.kappa == k2.kappa
    assert np.array_equal(transition_counts(i, s, 4), transition_counts_files(pi, ps, 4))
    codes, nodata = class_codes(pi)
    assert codes.tolist() == [1, 2, 3, 4] and nodata == 255


def test_landscape_patches_join_across_strips(make_tif, tiny_strips):
    # One snake-shaped patch spanning every strip, diagonal joins included.
    m = np.ones((40, 10), np.uint8)
    for r in range(40):
        m[r, abs(r % 16 - 8)] = 2
    p = make_tif("snake.tif", m, nodata=255)
    a = score_run(m, m, m, 2, 255, 1.0, (1,))
    b = score_run_files(p, p, p, 2, 255, 1.0, (1,))
    assert a["class2_patch_count"] == b["class2_patch_count"] == 1.0
    assert {k: v for k, v in a.items() if k.startswith("class")} == \
        {k: v for k, v in b.items() if k.startswith("class")}


# ---------------------------------------------------------------- CARS large

def _cars_inputs(make_tif, h=48, w=40):
    m = np.ones((h, w), np.uint8)
    m[h // 2 - 3:h // 2 + 3, w // 2 - 3:w // 2 + 3] = 2
    start = make_tif("start.tif", m, nodata=255)
    pots = [make_tif("p1.tif", np.ones((h, w), np.uint8), nodata=0),
            make_tif("p2.tif", np.full((h, w), 1 + round(254 * 0.97), np.uint8), nodata=0)]
    return start, pots, m


def _cparams(**kw):
    base = dict(neighborhood_weights=[1.0, 1.0], transition_matrix=[[1, 1], [1, 1]], seed=1)
    base.update(kw)
    return CARSParams(**base)


@pytest.mark.parametrize("threads", [1, 4])
def test_cars_large_meets_demand_and_is_reproducible(make_tif, tmp_path, threads):
    start, pots, m = _cars_inputs(make_tif)
    total = m.size
    demand = [[total - 200, 200]]
    maps = []
    for k in range(2):
        res = run_cars(start, pots, tmp_path / f"o{k}", _cparams(demand=demand, threads=threads),
                       large=True, scratch=tmp_path / f"s{k}", tile=16)
        st, = res.stages
        assert st.stop_reason == "deviation_zero" and st.counts == demand[0]
        out = read_raster(st.path)
        assert np.bincount(out.data.ravel(), minlength=3)[1:].tolist() == demand[0]
        assert (out.data[m == 2] == 2).all()
        assert not (tmp_path / f"s{k}").exists()        # scratch removed
        maps.append(out.data)
    assert np.array_equal(maps[0], maps[1])


def test_cars_large_never_overshoots_demand(make_tif, tmp_path):
    # Every cell wants to convert at once; acceptance must stop exactly at demand.
    start, pots, m = _cars_inputs(make_tif)
    demand = [[m.size - 60, 60]]
    for threads in (1, 8):
        res = run_cars(start, pots, tmp_path / f"o{threads}",
                       _cparams(demand=demand, threads=threads, expansion_coef=1.0),
                       large=True, tile=8)
        assert res.stages[0].counts == demand[0]


def test_cars_large_pairs_restriction_and_float_bands(make_tif, tmp_path):
    h, w = 36, 30
    m = _class_map(9, h, w, cuts=(0.5, 0.8), nodata_share=0.0)
    start = make_tif("start.tif", m, nodata=255)
    rng = np.random.default_rng(2)
    bands = [make_tif(f"p{k}.tif", ndimage.gaussian_filter(rng.random((h, w)), 2), nodata=-9999.0)
             for k in range(3)]
    restrict = np.ones((h, w), np.uint8)
    restrict[:5] = 0
    rp = make_tif("r.tif", restrict, nodata=255)
    c0 = np.bincount(m.ravel(), minlength=4)[1:]
    demand = [[int(c0[0] - 30), int(c0[1] + 10), int(c0[2] + 20)]]
    p = CARSParams(neighborhood_weights=[1.0, 0.6, 0.3], transition_matrix=[[1] * 3] * 3,
                   demand=demand, seed=4, threads=2)
    for pair in (False, True):
        stack = [bands] * 3 if pair else bands
        res = run_cars(start, stack, tmp_path / f"o{pair}", p, constraint_path=rp, large=True,
                       tile=8)
        out = read_raster(res.stages[0].path).data
        assert np.array_equal(out[:5], m[:5])          # restricted rows never change
        assert res.stages[0].counts == np.bincount(out.ravel(), minlength=4)[1:].tolist()


def test_cars_large_is_statistically_equivalent(make_tif, tmp_path):
    """Over several seeds, large maps agree with normal maps about as well as normal maps agree
    with each other, and the amount of change is alike."""
    h, w = 80, 64
    m = _class_map(3, h, w, cuts=(0.6, 0.9), nodata_share=0.0)
    start = make_tif("start.tif", m, nodata=255)
    rng = np.random.default_rng(7)
    pots = []
    for k in range(3):
        f = ndimage.gaussian_filter(rng.normal(size=(h, w)), 4)
        f = (f - f.min()) / (f.max() - f.min())
        pots.append(make_tif(f"p{k}.tif", (1 + np.trunc(254 * f)).astype(np.uint8), nodata=0))
    c0 = np.bincount(m.ravel(), minlength=4)[1:]
    demand = [[int(c0[0] - 250), int(c0[1] + 100), int(c0[2] + 150)]]

    def maps(large, threads):
        out = []
        for seed in range(8):
            p = CARSParams(neighborhood_weights=[1.0, 0.6, 0.3], transition_matrix=[[1] * 3] * 3,
                           demand=demand, seed=seed, threads=threads, patch_decay=0.5,
                           expansion_coef=0.1, seed_fraction=0.001)
            res = run_cars(start, pots, tmp_path / f"o{large}{threads}{seed}", p, large=large,
                           tile=16)
            out.append(read_raster(res.stages[0].path).data)
        return out

    normal = maps(False, 1)

    def agree(xs, ys):
        return np.mean([kappa_arrays(x, y, 255, 3).kappa for x in xs for y in ys if x is not y])

    def changed(xs):
        return np.mean([(x != m).mean() for x in xs])

    base = agree(normal, normal)
    for threads in (1, 4):
        large = maps(True, threads)
        assert abs(agree(large, normal) - base) < 0.05
        assert abs(changed(large) - changed(normal)) < 0.5 * changed(normal) + 0.005


# ---------------------------------------------------------------- pipeline

def test_pipeline_forced_large_runs_and_records_plan(tiny_experiment, tmp_path, tiny_strips):
    normal = Experiment.from_yaml(tiny_experiment).run()
    _edit(tiny_experiment, lambda d: d.update(memory={"mode": "large"}, output="out_large"))
    large = Experiment.from_yaml(tiny_experiment).run()
    assert [r.status for r in large.runs] == ["done", "done"]
    rec = json.loads((large.output / "provenance.json").read_text())
    assert {s["path"] for s in rec["memory_plan"]["stages"].values()} == {"large"}
    log = (large.output / "run.log").read_text()
    assert "memory: leas: large path" in log and "memory: cars: large path" in log
    assert not (large.output / "scratch").exists()
    # LEAS and expansion are exact on the large path; CARS is statistically equivalent.
    for r in (1, 2):
        for band in sorted((normal.output / f"run_{r:03d}" / "maps").glob("potential_*.tif")):
            twin = large.output / f"run_{r:03d}" / "maps" / band.name
            assert np.array_equal(read_raster(band).data, read_raster(twin).data)
    assert np.array_equal(read_raster(normal.output / "shared/maps/expansion.tif").data,
                          read_raster(large.output / "shared/maps/expansion.tif").data)
    for r in large.runs:
        assert 0.0 <= r.metrics["fom"] <= 1.0 and "class5_patch_count" in r.metrics


def test_pipeline_large_evaluation_matches(tiny_experiment, tiny_strips):
    normal = Experiment.from_yaml(tiny_experiment).run()
    cfg = ExperimentConfig.from_yaml(tiny_experiment)
    exp = Experiment(cfg)
    ctx_stats = {"iterations": normal.runs[0].metrics["iterations"]}

    class Ctx:
        stats = ctx_stats
        seed_allocation = normal.runs[0].seed
    a = exp._metrics(Ctx, normal.runs[0].map_path)
    b = exp._metrics_large(Ctx, normal.runs[0].map_path)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])


def test_roomy_budget_keeps_outputs_identical(tiny_experiment):
    a = Experiment.from_yaml(tiny_experiment).run()
    _edit(tiny_experiment, lambda d: d.update(memory={"budget_gb": 1000}, output="out_b"))
    b = Experiment.from_yaml(tiny_experiment).run()
    for r in (1, 2):
        for f in sorted((a.output / f"run_{r:03d}" / "maps").glob("*.tif")):
            assert f.read_bytes() == (b.output / f"run_{r:03d}" / "maps" / f.name).read_bytes()
