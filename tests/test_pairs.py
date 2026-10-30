from pathlib import Path

import numpy as np
import pytest

from landuse_projector.io.raster import read_raster
from landuse_projector.potential.leas import HP_NODATA, LEASParams
from landuse_projector.potential.pairs import MIN_PAIR_SAMPLES, run_pair_potentials

H = W = 30
TM = [[1, 1, 0], [1, 1, 1], [0, 0, 1]]


@pytest.fixture
def maps(make_tif, tmp_path):
    rng = np.random.default_rng(8)
    rows, cols = np.mgrid[0:H, 0:W]
    t0 = (1 + (cols * 3) // W).astype(np.uint8)
    t1 = t0.copy()
    move = (t0 == 1) & (rng.random((H, W)) < 0.4) & (rows < 15)
    t1[move] = 2
    t1[0, 0] = 3                       # a single 1 -> 3 cell: too few to fit
    t0[5, 5] = 255
    a = make_tif("t0.tif", t0, nodata=255)
    b = make_tif("t1.tif", t1, nodata=255)
    make_tif("drv/rows.tif", (rows + rng.random((H, W))).astype(np.float32), nodata=-9999)
    make_tif("drv/cols.tif", (cols * 1.0).astype(np.float32), nodata=-9999)
    return a, b, tmp_path / "drv", t0, t1


def _params(**kw):
    base = dict(n_trees=5, mtry=2, sample_rate=0.3, threads=1, seed=2)
    base.update(kw)
    return LEASParams(**base)


def test_min_pair_samples():
    assert MIN_PAIR_SAMPLES == 10


def test_pair_outputs_and_fits(maps, tmp_path):
    a, b, drv, t0, t1 = maps
    res = run_pair_potentials(a, b, drv, tmp_path / "o", _params(), TM)
    out = res.paths
    assert len(out) == 3 and all(len(r) == 3 for r in out)
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == sorted(
        f"potential_{i}_to_{j}.tif" for i in (1, 2, 3) for j in (1, 2, 3))
    for i in range(3):
        for j in range(3):
            assert out[i][j].name == f"potential_{i + 1}_to_{j + 1}.tif"
            r = read_raster(out[i][j])
            assert r.dtype == "uint8" and r.nodata == 0
            assert not r.data[-1].any() and not r.data[:, -1].any()
            assert r.data[:-1, :-1].min() >= 1
    assert len(res.fits) == 9
    assert all(list(f) == ["from_class", "to_class", "allowed", "positives", "negatives", "used",
                           "fitted", "rmse"] for f in res.fits)
    assert [(f["from_class"], f["to_class"]) for f in res.fits] == [
        (i, j) for i in (1, 2, 3) for j in (1, 2, 3)]
    by = {(f["from_class"], f["to_class"]): f for f in res.fits}
    cand = (t0 >= 1) & (t0 <= 3) & (t1 >= 1) & (t1 <= 3)
    for (i, j), r in by.items():
        npos = int((cand & (t0 == i) & (t1 == j)).sum())
        nneg = int((cand & (t0 == i) & (t1 != j)).sum())
        assert r["allowed"] == TM[i - 1][j - 1] and r["positives"] == npos and r["negatives"] == nneg
        if r["fitted"]:
            m = min(npos, nneg, max(10, int(np.ceil(0.3 * (npos + nneg)))))
            assert r["used"] == m and r["rmse"] is not None
        else:
            assert r["used"] == 0 and r["rmse"] is None
    assert by[(1, 2)]["fitted"] == 1
    assert by[(1, 3)]["fitted"] == 0              # not allowed
    assert by[(3, 3)]["fitted"] == 0              # no negatives
    assert by[(2, 1)]["fitted"] == 0              # no positives
    # an unfitted pair has potential 0 on every valid cell
    assert np.all(read_raster(out[0][2]).data[:-1, :-1] == 1)
    # a fitted pair learns something
    p12 = read_raster(out[0][1]).data[:-1, :-1].astype(float)
    assert p12[:15].mean() > p12[15:].mean()


def test_pair_threads_and_seed(maps, tmp_path):
    a, b, drv, _, _ = maps
    x = run_pair_potentials(a, b, drv, tmp_path / "x", _params(threads=1), TM)
    y = run_pair_potentials(a, b, drv, tmp_path / "y", _params(threads=4), TM)
    for rx, ry in zip(x.paths, y.paths, strict=True):
        for px, py in zip(rx, ry, strict=True):
            assert np.array_equal(read_raster(px).data, read_raster(py).data)
    assert x.fits == y.fits


def test_pair_high_precision(maps, tmp_path):
    a, b, drv, _, _ = maps
    out = run_pair_potentials(a, b, drv, tmp_path / "x", _params(high_precision=True), TM).paths
    r = read_raster(out[0][1])
    assert r.dtype == "float64" and r.nodata == HP_NODATA
    assert np.all(r.data[-1] == HP_NODATA)
    assert np.all(read_raster(out[0][2]).data[:-1, :-1] == 0.0)


def test_pair_future_used_for_prediction(maps, make_tif, tmp_path):
    a, b, drv, _, _ = maps
    fut = make_tif("plan/cols2.tif", np.zeros((H, W), np.float32), nodata=-9999)
    x = run_pair_potentials(a, b, drv, tmp_path / "x", _params(), TM).paths
    y = run_pair_potentials(a, b, drv, tmp_path / "y", _params(), TM, future={"cols.tif": fut}).paths
    assert not np.array_equal(read_raster(x[0][1]).data, read_raster(y[0][1]).data)


def test_pair_bad_matrix(maps, tmp_path):
    a, b, drv, _, _ = maps
    with pytest.raises(ValueError):
        run_pair_potentials(a, b, drv, tmp_path / "x", _params(), [[1, 1], [1]])


def test_pair_grid_mismatch(maps, make_tif, tmp_path):
    a, _, drv, _, _ = maps
    b = make_tif("small.tif", np.ones((10, 10), np.uint8), nodata=255)
    with pytest.raises(ValueError):
        run_pair_potentials(a, Path(b), drv, tmp_path / "x", _params(), TM)


def test_uint8_nodata_low_byte_candidates(make_tif, tmp_path, monkeypatch):
    from landuse_projector.potential import pairs
    t0 = np.ones((H, W), np.uint8)
    t0[:, W // 2:] = 2
    t1 = t0.copy()
    t1[:10, : W // 2] = 2
    pa, pb = make_tif("a.tif", t0, nodata=255), make_tif("b.tif", t1, nodata=255)
    rng = np.random.default_rng(1)
    make_tif("drv/r.tif", rng.random((H, W)).astype(np.float32), nodata=-9999)
    make_tif("drv/c.tif", rng.random((H, W)).astype(np.float32), nodata=-9999)
    real = pairs.read_raster

    def wide(path, *a, **k):                 # a TIFF cannot store 257 in uint8
        r = real(path, *a, **k)
        if r.dtype == "uint8":
            r.nodata = 257.0                 # low byte 1
        return r
    monkeypatch.setattr(pairs, "read_raster", wide)
    res = pairs.run_pair_potentials(pa, pb, tmp_path / "drv", tmp_path / "o", _params(),
                                    [[1, 1], [1, 1]])
    used = {(f["from_class"], f["to_class"]): f["positives"] + f["negatives"] for f in res.fits}
    assert used[(1, 1)] == 0 and used[(1, 2)] == 0
    assert used[(2, 1)] == H * (W - W // 2)
