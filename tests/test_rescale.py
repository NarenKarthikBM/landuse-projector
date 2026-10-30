import numpy as np
import pytest

from landuse_projector.io.raster import read_raster
from landuse_projector.potential.rescale import RESCALE_NODATA, rescale_bands


def _band(make_tif, name, arr, nodata=-9999, dtype=None):
    return make_tif(name, np.asarray(arr), nodata=nodata, dtype=dtype)


def test_rescale_rank_monotone(make_tif, tmp_path):
    v = np.array([[0.5, 3.0, 3.0], [9.0, -2.0, 7.0]], np.float64)
    p = _band(make_tif, "a/b.tif", v)
    out = rescale_bands([p], "rank", tmp_path / "o")
    assert out == [tmp_path / "o" / "potential_1.tif"]
    r = read_raster(out[0])
    assert r.dtype == "float64" and r.nodata == RESCALE_NODATA
    assert r.data.min() > 0 and r.data.max() == 1.0
    order_in, order_out = np.argsort(v, axis=None, kind="stable"), np.argsort(r.data, axis=None, kind="stable")
    np.testing.assert_array_equal(order_in, order_out)
    # ties share the mean rank: 3.0 twice at ranks 3 and 4 -> 3.5 / 6
    np.testing.assert_allclose(r.data[0, 1], 3.5 / 6)
    np.testing.assert_allclose(r.data[0, 0], 2 / 6)


def test_rescale_nodata_stays(make_tif, tmp_path):
    v = np.array([[1.0, -9999, np.nan], [4.0, 2.0, 3.0]])
    out = rescale_bands([_band(make_tif, "x.tif", v)], "rank", tmp_path)
    d = read_raster(out[0]).data
    assert d[0, 1] == RESCALE_NODATA and d[0, 2] == RESCALE_NODATA
    np.testing.assert_allclose(sorted(d[d != RESCALE_NODATA]), [0.25, 0.5, 0.75, 1.0])


def test_rescale_uint8_read_as_cars(make_tif, tmp_path):
    v = np.array([[1, 128, 255]], np.uint8)
    p = _band(make_tif, "u.tif", v, nodata=None)
    # no spread would copy; here spread exists, so rank applies on (v - 1) / 254
    d = read_raster(rescale_bands([p], "rank", tmp_path)[0]).data
    np.testing.assert_allclose(d, [[1 / 3, 2 / 3, 1]])


def test_rescale_no_spread_copied(make_tif, tmp_path):
    v = np.full((2, 2), 0.7)
    v[0, 0] = -9999
    out = rescale_bands([_band(make_tif, "c.tif", v)], "rank", tmp_path)
    d = read_raster(out[0]).data
    np.testing.assert_array_equal(d, v)


def test_rescale_nested_names(make_tif, tmp_path):
    a = _band(make_tif, "p/s.tif", np.arange(4.0).reshape(2, 2))
    b = _band(make_tif, "q/s.tif", np.arange(4.0).reshape(2, 2)[::-1])
    out = rescale_bands([[a, b], [b, a]], "quantile", tmp_path / "o")
    assert [[p.name for p in row] for row in out] == [
        ["potential_1_to_1.tif", "potential_1_to_2.tif"],
        ["potential_2_to_1.tif", "potential_2_to_2.tif"]]
    out = rescale_bands([[a, b], [b, a]], "quantile", tmp_path / "n", {1: "Crop", 2: "Built-up"})
    assert out[0][1].name == "potential_1_crop_to_2_built_up.tif"


def test_rescale_quantile_common_scale(make_tif, tmp_path):
    rng = np.random.default_rng(3)
    lo = rng.random((20, 20))
    hi = rng.random((20, 20)) * 100 + 50
    out = rescale_bands([_band(make_tif, "l.tif", lo), _band(make_tif, "h.tif", hi)],
                        "quantile", tmp_path)
    a, b = (read_raster(p).data for p in out)
    np.testing.assert_allclose(np.sort(a, axis=None), np.sort(b, axis=None))
    assert np.array_equal(np.argsort(lo, axis=None), np.argsort(a, axis=None))
    ref = np.mean([np.quantile(lo, np.linspace(0, 1, 1001)),
                   np.quantile(hi, np.linspace(0, 1, 1001))], axis=0)
    assert a.min() >= ref[0] and a.max() <= ref[-1]


def test_rescale_bad_mode(make_tif, tmp_path):
    with pytest.raises(ValueError):
        rescale_bands([_band(make_tif, "x.tif", np.arange(4.0).reshape(2, 2))], "zscore", tmp_path)


def test_rescale_names_and_class_names(make_tif, tmp_path):
    a = _band(make_tif, "in/x.tif", np.arange(4.0).reshape(2, 2))
    b = _band(make_tif, "in/y.tif", np.arange(4.0).reshape(2, 2))
    out = rescale_bands([a, b], "rank", tmp_path / "o", {1: "Crop land", 2: "Built-up"})
    assert [p.name for p in out] == ["potential_1_crop_land.tif", "potential_2_built_up.tif"]
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == [p.name for p in out]


def test_rescale_keeps_inputs(make_tif, tmp_path):
    a = _band(make_tif, "in/a.tif", np.arange(4.0).reshape(2, 2))
    b = _band(make_tif, "in/b.tif", np.arange(4.0).reshape(2, 2)[::-1])
    before = [a.read_bytes(), b.read_bytes()]
    rescale_bands([a, b], "rank", tmp_path / "o")
    assert [a.read_bytes(), b.read_bytes()] == before


def test_rescale_in_place(make_tif, tmp_path):
    v = np.array([[0.5, 3.0], [9.0, -2.0]])
    a = _band(make_tif, "o/potential_1.tif", v)
    b = _band(make_tif, "o/potential_2.tif", v[::-1])
    out = rescale_bands([a, b], "rank", tmp_path / "o")
    assert out == [a, b]
    np.testing.assert_allclose(read_raster(a).data, [[2 / 4, 3 / 4], [1.0, 1 / 4]])
    np.testing.assert_allclose(read_raster(b).data, [[1.0, 1 / 4], [2 / 4, 3 / 4]])
