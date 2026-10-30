import numpy as np
import pytest
import rasterio

from landuse_projector.io.raster import (
    exact_minmax,
    read_raster,
    stem_minus4,
    write_raster,
)


def test_roundtrip_byte_keeps_grid_nodata_and_no_compression(make_tif, tmp_path):
    src = make_tif("a.tif", np.array([[1, 2], [3, 255]], np.uint8), nodata=255)
    r = read_raster(src)
    out = write_raster(tmp_path / "o/b.tif", r.data, r.grid, "uint8", 255)
    with rasterio.open(out) as ds:
        assert ds.compression is None and not ds.profile.get("tiled", False)
        assert ds.nodata == 255 and ds.dtypes[0] == "uint8"
    assert read_raster(out).grid.same_as(r.grid)


def test_write_3d_sets_nodata_via_band1(make_tif, tmp_path):
    src = make_tif("a.tif", np.zeros((2, 2, 2), np.uint8))
    g = read_raster(src).grid
    out = write_raster(tmp_path / "t.tif", np.ones((2, 2, 2), np.uint8), g, "uint8", 255)
    with rasterio.open(out) as ds:
        assert ds.count == 2
        # GTiff stores one file-wide GDAL_NODATA tag, so GDAL reports it for every
        # band; per-band-2 absence is not representable. We only set it once (band 1).
        assert ds.nodatavals[0] == 255
    assert read_raster(out, all_bands=True).data.shape == (2, 2, 2)


def test_exact_minmax_skips_nodata():
    assert exact_minmax(np.array([0, 3, 7, 255]), 255) == (0, 7)
    assert exact_minmax(np.array([0, 3]), None) == (0, 3)


def test_exact_minmax_all_nodata_raises():
    with pytest.raises(ValueError):
        exact_minmax(np.array([5, 5]), 5)


def test_stem_minus4():
    assert stem_minus4("C:/x/DevPotential.tif") == "C:/x/DevPotential"
    assert stem_minus4("out/a.TIF") == "out/a"
    with pytest.raises(ValueError):
        stem_minus4("out/sim")


def test_make_tif_subfolder_and_dtype_inference(make_tif):
    p = make_tif("drv/d1.tif", np.array([[1.5]], np.float32))
    assert read_raster(p).dtype == "float32"


def test_exact_minmax_nan_nodata():
    a = np.array([[np.nan, 2.0], [5.0, np.nan]])
    assert exact_minmax(a, float("nan")) == (2.0, 5.0)


def test_is_nodata_variants():
    from landuse_projector.io.raster import is_nodata
    a = np.array([1.0, np.nan, -9999.0])
    assert is_nodata(a, None).tolist() == [False, False, False]
    assert is_nodata(a, float("nan")).tolist() == [False, True, False]
    assert is_nodata(a, -9999.0).tolist() == [False, False, True]
    assert is_nodata(np.array([1, 2], np.uint8), float("nan")).tolist() == [False, False]
