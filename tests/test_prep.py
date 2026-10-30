from pathlib import Path

import numpy as np
import pytest
import rasterio

from landuse_projector.prep.convert import convert_to_uchar, to_uchar
from landuse_projector.prep.expansion import land_expansion

ROOT = Path(__file__).resolve().parent.parent
BHOPAL = ROOT / "reference" / "data" / "bhopal"
RUNS = ROOT / "reference" / "runs"


def _read(path):
    with rasterio.open(path) as ds:
        return ds.read(), ds.nodata, ds.dtypes[0]


# convert

def test_convert_int8_nodata():
    d = np.array([-128, -1, 0, 5, 127], np.int8)
    out = to_uchar(d, -128, 127)
    assert out.dtype == np.uint8
    assert out.tolist() == [255, 255, 255, 5, 127]


def test_convert_signed_byte_nodata_not_wrapped():
    d = np.array([128, 3], np.uint8)
    assert to_uchar(d, -128, 255).tolist() == [128, 3]


def test_convert_rules_ints():
    d = np.array([0, 1, 255, 256, 300, 600, 7], np.int32)
    assert to_uchar(d, 7, 500).tolist() == [255, 1, 255, 0, 44, 255, 255]


def test_convert_floats_truncate_and_wrap():
    d = np.array([0.5, 1.9, 256.7, np.nan, np.inf, -2.0, 3.0], np.float32)
    out = to_uchar(d, -9999.0, 1000.0)
    assert out.tolist() == [0, 1, 0, 255, 255, 255, 3]


def test_convert_float_nan_nodata():
    d = np.array([np.nan, 2.0])
    assert to_uchar(d, float("nan"), 10.0).tolist() == [255, 2]


def test_convert_file_multiband_max_from_band1(make_tif, tmp_path):
    b1 = np.array([[1, 2], [3, 0]], np.int16)
    b2 = np.array([[5, 4], [300, 1]], np.int16)
    src = make_tif("in/map1234.tif", np.stack([b1, b2]), nodata=0)
    out = convert_to_uchar(src, tmp_path / "o")
    assert out == tmp_path / "o" / "map1234_uint8.tif"
    data, nd, dt = _read(out)
    assert dt == "uint8" and nd == 255 and data.shape == (2, 2, 2)
    assert data[0].tolist() == [[1, 2], [3, 255]]
    assert data[1].tolist() == [[255, 255], [255, 1]]
    with rasterio.open(src) as a, rasterio.open(out) as b:
        assert a.transform == b.transform and a.crs == b.crs


@pytest.mark.bhopal
@pytest.mark.skipif(not (RUNS / "B-CONV/outputs").is_dir(), reason="reference runs not present")
@pytest.mark.parametrize("name", [
    "landexp00_10_landuse_1to2", "lulc_2010", "lulc_2020_observed"])
def test_convert_matches_ref(name, tmp_path):
    src = (RUNS / "B-EXP/outputs" / f"{name}.tif") if name.startswith("landexp") \
        else BHOPAL / f"{name}.tif"
    out = convert_to_uchar(src, tmp_path)
    got, nd, dt = _read(out)
    want, wnd, wdt = _read(RUNS / "B-CONV/outputs" / f"{name}_uc.tif")
    assert (dt, nd, got.shape) == (wdt, wnd, want.shape)
    assert np.array_equal(got, want)


@pytest.mark.bhopal
@pytest.mark.skipif(not BHOPAL.is_dir(), reason="Bhopal data not present")
def test_convert_lulc_2000_identity(tmp_path):
    """The saved lulc_2000_uc.tif of B-CONV is a copy of the expansion output (byte-identical
    hash in its manifest), so it is not usable as an oracle; the rule gives 0 to 255 only."""
    got = _read(convert_to_uchar(BHOPAL / "lulc_2000.tif", tmp_path))[0]
    raw = _read(BHOPAL / "lulc_2000.tif")[0]
    assert np.array_equal(got, raw)


# expansion

def _maps(make_tif, a, b, nodata=255):
    return [make_tif("a.tif", np.array(a, np.uint8), nodata=nodata),
            make_tif("b.tif", np.array(b, np.uint8), nodata=nodata)]


def test_expansion_plain_rule(make_tif, tmp_path):
    a = [[1, 2, 3], [1, 1, 255], [2, 0, 4]]
    b = [[1, 3, 3], [2, 1, 1], [2, 1, 0]]
    outs = land_expansion(_maps(make_tif, a, b), tmp_path / "o/exp.tif", edge_offbyone=False)
    assert outs == [tmp_path / "o/exp.tif"]
    assert [p.name for p in (tmp_path / "o").iterdir()] == ["exp.tif"]
    data, nd, dt = _read(outs[0])
    assert dt == "uint8" and nd == 255 and data.shape == (1, 3, 3)
    assert data[0].tolist() == [[0, 3, 0], [2, 0, 255], [0, 1, 0]]


def test_expansion_three_maps_names_and_invalid_everywhere(make_tif, tmp_path):
    m = [make_tif(f"m{i}.tif", np.array(v, np.uint8), nodata=255)
         for i, v in enumerate([[[1, 2]], [[1, 255]], [[2, 2]]])]
    outs = land_expansion(m, tmp_path / "e.tif", edge_offbyone=False)
    assert outs == [tmp_path / "e_1to2.tif", tmp_path / "e_2to3.tif"]
    assert not (tmp_path / "e.tif").exists()
    assert _read(outs[0])[0][0].tolist() == [[0, 255]]
    assert _read(outs[1])[0][0].tolist() == [[2, 255]]


def test_expansion_refuses(make_tif, tmp_path):
    a = make_tif("a.tif", np.ones((3, 3), np.uint8), nodata=255)
    with pytest.raises(ValueError):
        land_expansion([a], tmp_path / "e.tif")
    b = make_tif("b.tif", np.ones((4, 3), np.uint8), nodata=255)
    with pytest.raises(ValueError):
        land_expansion([a, b], tmp_path / "e.tif")


def test_expansion_edge_rule(make_tif, tmp_path):
    rng = np.random.default_rng(0)
    h, w = 6, 5
    a = rng.integers(1, 4, (h, w))
    b = rng.integers(1, 4, (h, w))
    a[2, 0] = 255
    plain = _read(land_expansion(_maps(make_tif, a, b), tmp_path / "p.tif",
                                 edge_offbyone=False)[0])[0][0]
    edge = _read(land_expansion(_maps(make_tif, a, b), tmp_path / "q.tif")[0])[0][0]
    assert (edge[h - 1] == 255).all()
    assert edge[h - 2, w - 1] == 255
    for r in range(h - 2):
        assert edge[r, w - 1] == plain[r + 1, 0]
    assert edge[1, w - 1] == 255
    assert np.array_equal(edge[: h - 1, : w - 1], plain[: h - 1, : w - 1])


def test_expansion_valid_range_and_class_zero(make_tif, tmp_path):
    a = [[0, 1], [2, 3]]
    b = [[1, 0], [2, 3]]
    out = land_expansion(_maps(make_tif, a, b, nodata=None), tmp_path / "e.tif",
                         edge_offbyone=False)[0]
    assert _read(out)[0][0].tolist() == [[1, 0], [0, 0]]


_EXP = RUNS / "B-EXP"


@pytest.mark.bhopal
@pytest.mark.skipif(not (_EXP / "outputs").is_dir(), reason="reference runs not present")
def test_expansion_matches_ref(tmp_path):
    paths = [BHOPAL / "lulc_2000.tif", BHOPAL / "lulc_2010.tif"]
    outs = land_expansion(paths, tmp_path / "landexp00_10.tif")
    got, nd, dt = _read(outs[0])
    want, wnd, wdt = _read(_EXP / "outputs/landexp00_10_landuse_1to2.tif")
    assert (dt, nd, got.shape) == (wdt, wnd, want.shape)
    assert np.array_equal(got, want)
    assert outs == [tmp_path / "landexp00_10.tif"]
