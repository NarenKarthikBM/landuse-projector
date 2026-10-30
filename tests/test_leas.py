import dataclasses
from pathlib import Path

import numpy as np
import pytest

from landuse_projector.io.raster import read_raster
from landuse_projector.potential import leas
from landuse_projector.potential.forest import HardVoteForest
from landuse_projector.potential.gbm import BoostedModel
from landuse_projector.potential.leas import HP_NODATA, LEASParams, make_model, run_leas

ROOT = Path(__file__).resolve().parent.parent
BHOPAL = ROOT / "reference" / "data" / "bhopal"
RUNS = ROOT / "reference" / "runs"
H = W = 24
NAMES = ["a_dist.tif", "B_elev.tif", "c_rand.tif"]


@pytest.fixture
def small(make_tif, tmp_path):
    """A 24 x 24 map with classes 1 to 3 and nodata 255, and 3 drivers."""
    rng = np.random.default_rng(5)
    rows, cols = np.mgrid[0:H, 0:W]
    m = (1 + (cols * 3) // W).astype(np.uint8)
    m[rng.random((H, W)) < 0.15] = 255
    mp = make_tif("map.tif", m, nodata=255)
    for name, arr in zip(NAMES, (cols * 2.0 + rng.random((H, W)), rows * 1.0,
                                 rng.random((H, W)) * 9), strict=True):
        make_tif(f"drv/{name}", arr.astype(np.float32), nodata=-9999)
    return mp, tmp_path / "drv", m


def _params(**kw):
    base = dict(n_trees=5, mtry=2, sample_rate=0.5, threads=1, seed=3)
    base.update(kw)
    return LEASParams(**base)


def _crlf_lines(path):
    raw = Path(path).read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert raw.endswith(b"\r\n")
    text = raw.decode("utf-8")
    assert "\n" not in text.replace("\r\n", "")
    return text[:-2].split("\r\n")


def test_make_model():
    assert isinstance(make_model(LEASParams(), 1), HardVoteForest)
    m = make_model(LEASParams(model="gbm", n_trees=7, learning_rate=0.2, max_leaf_nodes=9), 4)
    assert isinstance(m, BoostedModel)
    assert (m.n_iter, m.seed, m.learning_rate, m.max_leaf_nodes) == (7, 4, 0.2, 9)
    f = make_model(LEASParams(n_trees=3, mtry=2, threads=4), 9)
    assert (f.n_trees, f.mtry, f.seed, f.threads) == (3, 2, 9, 4)


def test_g():
    assert [leas._g(x) for x in (1.0, 0.168114, 1e-5, float("nan"), float("inf"))] == \
        ["1", "0.168114", "1e-05", "nan", "inf"]


def test_leas_outputs(small, tmp_path):
    mp, drv, m = small
    out = tmp_path / "out"
    res = run_leas(mp, drv, out, _params())
    assert [p.name for p in res.band_paths] == [f"potential_{k}.tif" for k in (1, 2, 3)]
    assert sorted(p.name for p in out.iterdir()) == [f"potential_{k}.tif" for k in (1, 2, 3)]
    assert res.update_band_paths == [] and res.allocated_paths == res.band_paths
    assert res.rmse.shape == (3,) and res.oob_rmse.shape == (3,)
    assert res.contributions.shape == (3, 3)
    assert res.positives.shape == (3,) and res.negatives.shape == (3,)
    assert res.drivers == [n[:-4] for n in sorted(NAMES, key=str.upper)]
    assert res.driver_min.shape == (3,) and res.driver_max.shape == (3,)
    assert res.driver_nodata == [-9999.0] * 3
    assert np.all(res.driver_min <= res.driver_max)
    for p in res.band_paths:
        r = read_raster(p)
        assert r.dtype == "uint8" and r.nodata == 0
        assert not r.data[-1].any() and not r.data[:, -1].any()
        assert r.data[:-1, :-1].min() >= 1             # map nodata cells still get a potential
    for k in range(3):
        assert np.isclose(res.contributions[k].sum(), 1.0, atol=1e-4)
    pos = [int(ln.split(":")[1]) for ln in res.log if ln.startswith("Positive:")]
    neg = [int(ln.split(":")[1]) for ln in res.log if ln.startswith("Negative:")]
    assert res.positives.tolist() == pos and res.negatives.tolist() == neg
    assert any(ln.startswith("Valid data : ") for ln in res.log)
    assert any(ln.startswith("Find and exclude invalid data: ") for ln in res.log)


def test_leas_driver_nodata_none(small, make_tif, tmp_path):
    mp, drv, m = small
    rng = np.random.default_rng(1)
    make_tif("drv/d_plain.tif", rng.random((H, W)).astype(np.float32))
    res = run_leas(mp, drv, tmp_path / "out", _params())
    assert res.drivers[-1] == "d_plain"
    assert res.driver_nodata == [-9999.0, -9999.0, -9999.0, None]


def test_leas_class_names(small, tmp_path):
    mp, drv, _ = small
    res = run_leas(mp, drv, tmp_path, _params(), class_names={1: "Crop land", 2: "", 3: "Built-up"})
    assert [p.name for p in res.band_paths] == [
        "potential_1_crop_land.tif", "potential_2.tif", "potential_3_built_up.tif"]


def test_leas_progress_logger(small, tmp_path, caplog):
    import logging
    mp, drv, _ = small
    logger = logging.getLogger("landuse_projector.progress")
    assert logger.propagate is False
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="landuse_projector.progress"):
            res = run_leas(mp, drv, tmp_path, _params())
    finally:
        logger.removeHandler(caplog.handler)
    assert [r.getMessage() for r in caplog.records if r.name == logger.name] == res.log


def test_leas_high_precision(small, tmp_path):
    mp, drv, _ = small
    res = run_leas(mp, drv, tmp_path / "Pot", _params(high_precision=True))
    r = read_raster(res.band_paths[0])
    assert r.dtype == "float64" and r.nodata == HP_NODATA
    assert np.all(r.data[-1] == HP_NODATA)
    inner = r.data[:-1, :-1]
    assert inner.min() >= 0 and inner.max() <= 1
    assert np.allclose(inner * 5, np.round(inner * 5))          # share of 5 trees


def test_byte_matches_high_precision(small, tmp_path):
    mp, drv, _ = small
    a = run_leas(mp, drv, tmp_path / "a", _params())
    b = run_leas(mp, drv, tmp_path / "b", _params(high_precision=True))
    for pa, pb in zip(a.band_paths, b.band_paths, strict=True):
        u, f = read_raster(pa).data, read_raster(pb).data
        ok = f != HP_NODATA
        assert np.array_equal(u[ok], np.trunc(254 * f[ok] + 1).astype(np.uint8))
        assert np.all(u[~ok] == 0)


def test_leas_threads_identical(small, tmp_path):
    mp, drv, _ = small
    a = run_leas(mp, drv, tmp_path / "t1", _params(threads=1))
    b = run_leas(mp, drv, tmp_path / "t4", _params(threads=4))
    for pa, pb in zip(a.band_paths, b.band_paths, strict=True):
        assert np.array_equal(read_raster(pa).data, read_raster(pb).data)
    assert np.array_equal(a.contributions, b.contributions)
    assert np.array_equal(a.positives, b.positives) and np.array_equal(a.negatives, b.negatives)


def test_seed_changes_output(small, tmp_path):
    mp, drv, _ = small
    a = run_leas(mp, drv, tmp_path / "a", _params(seed=1))
    b = run_leas(mp, drv, tmp_path / "b", _params(seed=2))
    assert any(not np.array_equal(read_raster(x).data, read_raster(y).data)
               for x, y in zip(a.band_paths, b.band_paths, strict=True))


def test_block_size_never_changes_output(small, tmp_path, monkeypatch):
    mp, drv, _ = small
    a = run_leas(mp, drv, tmp_path / "a", _params())
    monkeypatch.setattr(leas, "PREDICT_BLOCK_CELLS", 50)
    calls = []
    real = leas.predict_features

    def spy(*args, **kw):
        calls.append(1)
        return real(*args, **kw)
    monkeypatch.setattr(leas, "predict_features", spy)
    b = run_leas(mp, drv, tmp_path / "b", _params())
    assert len(calls) > 5
    for pa, pb in zip(a.band_paths, b.band_paths, strict=True):
        assert np.array_equal(read_raster(pa).data, read_raster(pb).data)


def test_module_lookups_patchable(small, tmp_path, monkeypatch):
    mp, drv, _ = small
    seen = {}
    real_stream, real_sample, real_model = leas.make_stream, leas.sample_map, leas.make_model

    def stream(kind, seed):
        seen["stream"] = (kind, seed)
        return real_stream(kind, seed)

    def sample(*a, **k):
        seen["sample"] = True
        return real_sample(*a, **k)

    def model(params, seed):
        seen.setdefault("model", 0)
        seen["model"] += 1
        return real_model(params, seed)
    monkeypatch.setattr(leas, "make_stream", stream)
    monkeypatch.setattr(leas, "sample_map", sample)
    monkeypatch.setattr(leas, "make_model", model)
    run_leas(mp, drv, tmp_path / "a", _params(seed=11))
    assert seen == {"stream": ("pcg64", 11), "sample": True, "model": 3}


def test_mtry_clamped_with_warning(small, tmp_path):
    mp, drv, _ = small
    res = run_leas(mp, drv, tmp_path / "a", _params(mtry=16))
    assert ("Warning: mtry (16) > number of features (3) the program automatally modified "
            "the mtry (mtry = 3)") in res.log
    assert "Trees: 5 NVar(mtry):3" in res.log


def test_missing_class_warns_and_gives_zero(make_tif, small, tmp_path):
    _, drv, m = small
    m2 = m.copy()
    m2[m2 == 2] = 1
    mp = make_tif("map2.tif", m2, nodata=255)
    res = run_leas(mp, drv, tmp_path / "a", _params())
    assert len(res.band_paths) == 3
    assert "Warning!!!... can not find Land use type(2) in the sampling set" in res.log
    b2 = read_raster(res.band_paths[1]).data
    assert np.all(b2[:-1, :-1] == 1) and np.all(b2[-1] == 0)
    assert np.all(np.isnan(res.contributions[1]))


def test_k2_without_class1_not_supported(make_tif, small, tmp_path):
    _, drv, m = small
    m2 = np.where(m == 255, 255, 2).astype(np.uint8)
    mp = make_tif("map2.tif", m2, nodata=255)
    with pytest.raises(NotImplementedError):
        run_leas(mp, drv, tmp_path / "a", _params())


def test_update_bands(small, make_tif, tmp_path):
    mp, drv, _ = small
    fut = make_tif("plan/elev2.tif", np.full((H, W), 3.0, np.float32), nodata=-9999)
    res = run_leas(mp, drv, tmp_path / "o", _params(), future={"B_elev.tif": fut})
    for p in res.update_band_paths:
        r = read_raster(p)
        assert r.dtype == "uint8" and r.nodata == 0
    plain = run_leas(mp, drv, tmp_path / "p", _params())
    for a, b in zip(res.band_paths, plain.band_paths, strict=True):
        assert np.array_equal(read_raster(a).data, read_raster(b).data)


def test_leas_future_names(small, make_tif, tmp_path):
    mp, drv, _ = small
    fut = make_tif("plan/elev2.tif", np.full((H, W), 3.0, np.float32), nodata=-9999)
    res = run_leas(mp, drv, tmp_path / "o", _params(), future={"B_elev.tif": fut},
                   class_names={1: "a", 2: "b", 3: "c"})
    assert [p.name for p in res.band_paths] == [f"potential_baseline_{k}_{c}.tif"
                                                for k, c in zip((1, 2, 3), "abc", strict=True)]
    assert [p.name for p in res.update_band_paths] == [f"potential_{k}_{c}.tif"
                                                       for k, c in zip((1, 2, 3), "abc", strict=True)]
    assert all("baseline" not in p.name for p in res.update_band_paths)
    assert res.allocated_paths == res.update_band_paths
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == sorted(
        p.name for p in res.band_paths + res.update_band_paths)


def test_pooled_single_pair_equals_plain(small, tmp_path):
    mp, drv, _ = small
    a = run_leas(mp, drv, tmp_path / "a", _params())
    b = run_leas([(mp, 2.0)], drv, tmp_path / "b", _params())
    for pa, pb in zip(a.band_paths, b.band_paths, strict=True):
        assert np.array_equal(read_raster(pa).data, read_raster(pb).data)


def test_pooled_maps(small, make_tif, tmp_path):
    mp, drv, m = small
    m2 = np.where(m == 255, 255, 4 - m).astype(np.uint8)
    m2[0, 0] = 4
    mp2 = make_tif("map2.tif", m2, nodata=255)
    res = run_leas([(mp, 1.0), (mp2, 0.5)], drv, tmp_path / "a", _params())
    assert len(res.band_paths) == 4
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            run_leas([(mp, 1.0), (mp2, bad)], drv, tmp_path / "b", _params())


def test_gbm_model(small, tmp_path):
    mp, drv, _ = small
    res = run_leas(mp, drv, tmp_path / "a", _params(model="gbm", n_trees=10, high_precision=True))
    r = read_raster(res.band_paths[0]).data
    inner = r[:-1, :-1]
    assert inner.min() >= 0 and inner.max() <= 1


def test_edge_offbyone_off(small, tmp_path):
    mp, drv, _ = small
    res = run_leas(mp, drv, tmp_path / "a", _params(edge_offbyone=False))
    assert read_raster(res.band_paths[0]).data.min() >= 1


def test_background_pool_replaces_positives(make_tif, tmp_path, monkeypatch):
    """0 cells form the pool; positives are replaced by pool rows labelled 0."""
    rows, cols = np.mgrid[0:H, 0:W]
    m = np.where(cols < 8, 0, np.where(cols < 16, 1, 2)).astype(np.uint8)
    mp = make_tif("pool/map.tif", m, nodata=255)
    make_tif("pool/drv/col.tif", cols.astype(np.float32), nodata=-9999)
    make_tif("pool/drv/row.tif", rows.astype(np.float32), nodata=-9999)
    fits = _capture_fits(monkeypatch)
    res = run_leas(mp, tmp_path / "pool/drv", tmp_path / "o",
                   _params(sample_rate=0.5, edge_offbyone=False))
    assert "Add some Backgroud Points for Type 1" in res.log      # neg/pos about 1: p = 0.1
    pos_counts = [int(ln.split(":")[1]) for ln in res.log if ln.startswith("Positive:")]
    for (x, label), n_pos in zip(fits, pos_counts, strict=True):
        assert len(label) == int(next(ln for ln in res.log if ln.startswith("Valid data")).split(":")[1])
        col = x[:, 0]
        from_pool = col < 7.5 / (W - 1)          # only pool cells lie in columns 0 to 7
        assert from_pool.any()
        assert np.all(label[from_pool] == 0)
        assert int(label.sum()) + int(from_pool.sum()) == n_pos
    # and no pool, no replacement
    m2 = np.where(m == 0, 255, m).astype(np.uint8)
    mp2 = make_tif("pool/map2.tif", m2, nodata=255)
    fits.clear()
    run_leas(mp2, tmp_path / "pool/drv", tmp_path / "o2",
             _params(sample_rate=0.5, edge_offbyone=False))
    assert not (fits[0][0][:, 0] < 7.5 / (W - 1)).any()


def _capture_fits(monkeypatch):
    """Record the (X, y) each LEAS model is fitted on."""
    fits = []
    real = leas.make_model

    def model(params, seed):
        m = real(params, seed)
        fit = m.fit

        def spy(X, y):
            fits.append((np.asarray(X, float).copy(), np.asarray(y).copy()))
            return fit(X, y)
        m.fit = spy
        return m
    monkeypatch.setattr(leas, "make_model", model)
    return fits


# Bhopal oracle (B-LEAS-BASE and its reference repeats)

_EXP_MAP = RUNS / "B-CONV" / "outputs" / "landexp00_10_landuse_1to2_uc.tif"
_REF_RUNS = ["B-LEAS-BASE", "B-LEAS-REP-01", "B-LEAS-REP-02"]
_have_runs = all((RUNS / r / "outputs").is_dir() for r in _REF_RUNS) and _EXP_MAP.is_file()


ORACLE_SEEDS = range(40)
BHOPAL_PARAMS = LEASParams()          # reference defaults, as in B-LEAS-BASE
NO_NODATA_TEXT = -1e10                # what the reference's imageminmax.txt shows for a driver without nodata


@pytest.fixture(scope="module")
def bhopal_runs(tmp_path_factory):
    """LEAS at base settings on Bhopal, one run per oracle seed: (result, folder) per seed."""
    out = []
    for seed in ORACLE_SEEDS:
        d = tmp_path_factory.mktemp(f"bhopal_leas_{seed}")
        res = run_leas(_EXP_MAP, BHOPAL / "drivers", d / "outputs",
                       dataclasses.replace(BHOPAL_PARAMS, seed=seed))
        out.append((res, d))
    return out


@pytest.fixture(scope="module")
def bhopal_run(bhopal_runs):
    return bhopal_runs[0]


def _prob(path):
    r = read_raster(path)
    assert r.dtype == "uint8"
    return r.data, r.data > 0


def _auc(score, label):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(label, score)


def _r(a, av, b, bv):
    both = av & bv
    return np.corrcoef(a[both].astype(float), b[both].astype(float))[0, 1]


@pytest.mark.bhopal
@pytest.mark.skipif(not (BHOPAL.is_dir() and _have_runs), reason="reference runs not present")
def test_leas_vs_ref(bhopal_runs):
    """Spec 6 per class over 40 seeds: mean AUC within the reference AUC range plus or minus 0.02."""
    exp = read_raster(_EXP_MAP).data
    misses = []
    for k in range(1, 6):
        ref = [_prob(RUNS / r / "outputs" / f"DevPotential_band_{k}.tif") for r in _REF_RUNS]
        base, bv = ref[0]
        r_floor = min(_r(*ref[i], *ref[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
        aucs = [_auc((x[v].astype(float) - 1) / 254, exp[v] == k) for x, v in ref]
        rs, port_aucs = [], []
        for res, _ in bhopal_runs:
            assert len(res.band_paths) == 5
            port, pv = _prob(res.band_paths[k - 1])
            rs.append(_r(base, bv, port, pv))
            port_aucs.append(_auc((port[pv].astype(float) - 1) / 254, exp[pv] == k))
        r_mean, auc_mean = float(np.mean(rs)), float(np.mean(port_aucs))
        lo, hi = min(aucs) - 0.02, max(aucs) + 0.02
        print(f"class {k}: mean AUC {auc_mean:.4f} (allowed {lo:.4f} to {hi:.4f}); "
              f"mean r {r_mean:.3f} (reference-vs-reference floor {r_floor:.3f})")
        # r is reported, not gated, by maintainer ruling; fidelity is judged by the Task 9 FoM checks.
        if not lo <= auc_mean <= hi:
            misses.append(f"class {k} mean AUC {auc_mean:.4f} outside {lo:.4f} to {hi:.4f}")
    assert not misses, misses


@pytest.mark.bhopal
@pytest.mark.skipif(not (BHOPAL.is_dir() and _have_runs), reason="reference runs not present")
def test_leas_numbers_vs_ref(bhopal_run):
    res, _ = bhopal_run
    ref = RUNS / "B-LEAS-BASE"
    for k in range(1, 6):
        mine, theirs = read_raster(res.band_paths[k - 1]), read_raster(
            ref / "outputs" / f"DevPotential_band_{k}.tif")
        assert (mine.dtype, mine.nodata, mine.data.shape) == (theirs.dtype, theirs.nodata,
                                                             theirs.data.shape)
        assert np.array_equal(mine.data == 0, theirs.data == 0)
    assert res.contributions.shape == (5, len(res.drivers))
    # min and max: the reference's multi-thread runs differ on some drivers (not reproduced), so ours
    # must equal the value of at least one reference run.
    runs = [_crlf_lines(RUNS / r / "Parameterfile" / "imageminmax.txt") for r in _REF_RUNS]
    assert all(len(b) == len(res.drivers) for b in runs)
    for j, name in enumerate(res.drivers):
        theirs = [b[j].split(" ") for b in runs]
        assert Path(theirs[0][0].split("\\")[-1]).stem == name
        mine = [leas._g(res.driver_min[j]), leas._g(res.driver_max[j])]
        assert any(mine == t[1:3] for t in theirs), (name, mine, theirs)
        nd = res.driver_nodata[j]
        assert all(leas._g(NO_NODATA_TEXT if nd is None else nd) == t[3] for t in theirs), name
    # The numeric settings the reference ran with are the ones used here.
    lines = _crlf_lines(ref / "Parameterfile" / "LEASparameters.tmp")
    tags = {lines[i]: lines[i + 1] for i in range(len(lines) - 1) if lines[i].startswith("<")}
    p = BHOPAL_PARAMS
    assert float(tags["<Input sampling rate>"]) == p.sample_rate
    assert int(tags["<mTry>"]) == p.mtry
    assert int(tags["<Input the number of trees>"]) == p.n_trees
    assert int(tags["<Input thread count>"]) == p.threads
    assert bool(int(tags["<High precision>"])) == p.high_precision
