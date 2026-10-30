import warnings

import numpy as np
import pytest

from landuse_projector.io.raster import read_raster
from landuse_projector.potential.drivers import (
    list_drivers,
    load_drivers,
    predict_features,
    train_features,
)


def _grid(make_tif, h=6, w=5):
    return read_raster(make_tif("map.tif", np.ones((h, w), np.uint8), nodata=255)).grid


def test_list_order_and_filters(make_tif, tmp_path):
    a = np.ones((4, 4), np.float32)
    for name in ("b.tif", "A.TIF", "c.Tif", "._b.tif", "a2.tiff"):
        make_tif(f"d/{name}", a)
    (tmp_path / "d" / "notes.txt").write_text("x")
    (tmp_path / "d" / "sub.tif").mkdir()
    with pytest.warns(UserWarning, match="._b.tif"):
        names = [p.name for p in list_drivers(tmp_path / "d")]
    assert names == ["A.TIF", "b.tif", "c.Tif"]
    (tmp_path / "e").mkdir()
    with pytest.raises(ValueError):
        list_drivers(tmp_path / "e")


def test_window_minmax(make_tif, tmp_path):
    g = _grid(make_tif)
    d = np.arange(30, dtype=np.float32).reshape(6, 5)
    d[0, 0] = -9999
    make_tif("d/x.tif", d, nodata=-9999)
    s = load_drivers(tmp_path / "d", g)
    assert s.cover == (5, 4)
    assert s.vmin[0] == 1 and s.vmax[0] == 23      # last row and column left out
    s = load_drivers(tmp_path / "d", g, edge_offbyone=False)
    assert s.cover == (6, 5)
    assert s.vmax[0] == 29
    assert s.data.shape == (1, 6, 5) and s.data.dtype == np.float64
    assert s.nodata == [-9999]


def test_off_grid_and_unknown_future(make_tif, tmp_path):
    g = _grid(make_tif)
    make_tif("d/x.tif", np.ones((6, 4), np.float32))
    with pytest.raises(ValueError):
        load_drivers(tmp_path / "d", g)
    make_tif("e/x.tif", np.ones((6, 5), np.float32))
    make_tif("f/x.tif", np.ones((6, 5), np.float32))
    with pytest.raises(ValueError):
        load_drivers(tmp_path / "e", g, future={"y.tif": tmp_path / "f/x.tif"})
    make_tif("f/bad.tif", np.ones((5, 5), np.float32))
    with pytest.raises(ValueError):
        load_drivers(tmp_path / "e", g, future={"x.tif": tmp_path / "f/bad.tif"})


def test_future_merges_scale(make_tif, tmp_path):
    g = _grid(make_tif)
    make_tif("d/x.tif", np.full((6, 5), 10.0, np.float32) + np.arange(5), nodata=-1)
    fut = np.full((6, 5), 3.0, np.float32)
    fut[5, 4] = 50                                # whole grid counts for the planned raster
    make_tif("f/x2.tif", fut, nodata=-1)
    s = load_drivers(tmp_path / "d", g, future={"x.tif": tmp_path / "f/x2.tif"})
    assert s.vmin[0] == 3 and s.vmax[0] == 50
    assert list(s.future) == [0]
    X, valid = predict_features(s, use_future=True)
    assert X.shape == (30, 1)
    assert np.isclose(X[0, 0], 0.0)
    X0, _ = predict_features(s)
    assert np.isclose(X0[0, 0], (10 - 3) / 47)


def test_driver_clamp(make_tif, tmp_path):
    g = _grid(make_tif)
    d = np.tile(np.arange(5, dtype=np.float32) * 10, (6, 1))     # 0..40
    d[1, 1] = -9999                               # undeclared fill
    make_tif("d/a.tif", d)
    s = load_drivers(tmp_path / "d", g)
    assert s.vmin[0] == 0 and s.vmax[0] == 30     # min -9999 set to 0
    X, invalid, outside = train_features(s, np.array([1, 1]), np.array([1, 2]))
    assert invalid.tolist() == [True, False]      # below min: dropped in training
    assert np.isclose(X[1, 0], 20 / 30)
    Xp, valid = predict_features(s)
    assert valid[1 * 5 + 1] and Xp[1 * 5 + 1, 0] == 0.0    # clipped to 0 in prediction
    s = load_drivers(tmp_path / "d", g, min_clamp_9998=False)
    assert s.vmin[0] == -9999


def test_driver_huge_fill_no_overflow(make_tif, tmp_path):
    g = _grid(make_tif)
    d = np.tile(np.arange(5, dtype=np.float32), (6, 1))
    d[2, 2] = -3.4e38
    make_tif("d/declared.tif", d, nodata=-3.4e38)
    make_tif("d/undeclared.tif", d)
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        for clamp in (True, False):
            s = load_drivers(tmp_path / "d", g, min_clamp_9998=clamp)
            assert s.vmin[0] == 0 and s.vmax[0] == 3
            X, invalid, _ = train_features(s, np.array([2, 0]), np.array([2, 3]))
            assert np.all(np.isfinite(X))
            Xp, valid = predict_features(s)
            assert np.all(np.isfinite(Xp)) and Xp.min() >= 0 and Xp.max() <= 1
            assert not valid[2 * 5 + 2]           # declared nodata at (2, 2)
        assert s.vmin[1] < -1e38                  # no clamp: the fill sets the min


def test_float64_fill_with_small_span_no_overflow(make_tif, tmp_path):
    # Wuhan's precipitation and temperature drivers: float64 fill -1.7e308, range narrower than 1.
    g = _grid(make_tif)
    d = np.tile(np.linspace(16.5, 17.3, 5), (6, 1))
    d[2, 2] = -1.7e308
    make_tif("d/declared.tif", d, nodata=-1.7e308)
    make_tif("d/undeclared.tif", d)
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        s = load_drivers(tmp_path / "d", g)
        X, invalid, _ = train_features(s, np.array([2, 0]), np.array([2, 3]))
        Xp, valid = predict_features(s)
    assert invalid[0] and np.all(np.isfinite(X)) and X[0].tolist() == [0.0, 0.0]
    assert np.all(np.isfinite(Xp)) and Xp.min() >= 0 and Xp.max() <= 1
    assert not valid[2 * 5 + 2] and Xp[2 * 5 + 2].tolist() == [0.0, 0.0]


def test_constant_driver_scales_to_zero(make_tif, tmp_path):
    g = _grid(make_tif)
    make_tif("d/c.tif", np.full((6, 5), 7.0, np.float32))
    with pytest.warns(UserWarning):
        s = load_drivers(tmp_path / "d", g)
    X, valid = predict_features(s)
    assert np.all(X[valid] == 0)
    Xt, invalid, _ = train_features(s, np.array([0]), np.array([0]))
    assert not invalid[0] and Xt[0, 0] == 0


def test_train_features_outside_and_invalid(make_tif, tmp_path):
    g = _grid(make_tif)
    d = np.arange(30, dtype=np.float32).reshape(6, 5)
    d[2, 3] = -1
    make_tif("d/x.tif", d, nodata=-1)
    s = load_drivers(tmp_path / "d", g)
    X, invalid, outside = train_features(s, np.array([5, 0, 2, 3]), np.array([0, 4, 3, 1]))
    assert X.dtype == np.float32 and X.shape == (4, 1)
    assert outside.tolist() == [True, True, False, False]
    assert invalid.tolist() == [False, False, True, False]
    assert X[0, 0] == 0 and X[1, 0] == 0
    assert np.isclose(X[3, 0], (16 - 0) / 23)


def test_predict_rows_and_validity(make_tif, tmp_path):
    g = _grid(make_tif)
    d = np.arange(30, dtype=np.float64).reshape(6, 5)
    d[1, 1] = np.nan
    make_tif("d/x.tif", d, nodata=float("nan"), dtype="float64")
    s = load_drivers(tmp_path / "d", g)
    X, valid = predict_features(s)
    assert X.dtype == np.float64 and X.shape == (30, 1)
    v = valid.reshape(6, 5)
    assert not v[5].any() and not v[:, 4].any()
    assert not v[1, 1] and v[0, 0]
    Xb, vb = predict_features(s, rows=slice(2, 4))
    assert np.array_equal(Xb, X[10:20]) and np.array_equal(vb, valid[10:20])


def test_planned_nodata_differing_from_driver_warns(make_tif, tmp_path):
    g = _grid(make_tif)
    make_tif("d/x.tif", np.full((6, 5), 10.0, np.float32), nodata=-9999)
    make_tif("f/x2.tif", np.full((6, 5), 3.0, np.float32), nodata=-1)
    with pytest.warns(UserWarning, match=r"x2\.tif.*-1.*x\.tif.*-9999"):
        load_drivers(tmp_path / "d", g, future={"x.tif": tmp_path / "f/x2.tif"})


@pytest.mark.parametrize("own,planned", [(-9999, -9999), (np.nan, np.nan)])
def test_planned_nodata_equal_to_driver_is_silent(make_tif, tmp_path, own, planned):
    g = _grid(make_tif)
    make_tif("d/x.tif", np.full((6, 5), 10.0, np.float32), nodata=own)
    make_tif("f/x2.tif", np.full((6, 5), 3.0, np.float32), nodata=planned)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_drivers(tmp_path / "d", g, future={"x.tif": tmp_path / "f/x2.tif"})
