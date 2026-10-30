import numpy as np
import pytest

from landuse_projector.io.raster import read_raster
from landuse_projector.potential.neighbourhood import (
    NBHD_NODATA,
    class_shares,
    nbhd_name,
    prepare_neighbourhood_drivers,
    radius_in_cells,
)


def test_radius_in_cells():
    assert radius_in_cells(500, 100) == 5
    assert radius_in_cells(10, 100) == 1
    assert radius_in_cells(0, 100) == 1
    assert radius_in_cells(250, 100) == 3


def test_nbhd_name():
    assert nbhd_name(500, 3) == "nbhd_r500m_c3.tif"
    assert nbhd_name(37.5, 1) == "nbhd_r37.5m_c1.tif"


def test_class_shares_window():
    lulc = np.array([[1, 1, 2], [1, 2, 2], [3, 3, 3]], np.uint8)
    out = class_shares(lulc, None, 3, 1)
    assert out.shape == (3, 3, 3) and out.dtype == np.float32
    # radius 1 is a plus-shaped disc; centre cell (1, 1): self 2, up 1, left 1, right 2, down 3
    np.testing.assert_allclose(out[:, 1, 1], [2 / 5, 2 / 5, 1 / 5], rtol=1e-6)
    # corner (0, 0): cells 1 (self), 1 (right), 1 (down)
    np.testing.assert_allclose(out[:, 0, 0], [1, 0, 0])
    # edge cells count nothing beyond the edge: (2, 2) has self, up (2), left (3)
    np.testing.assert_allclose(out[:, 2, 2], [0, 1 / 3, 2 / 3])


def test_class_shares_disc_not_square():
    lulc = np.ones((5, 5), np.uint8)
    lulc[0, 0] = 2
    # radius 2, centre (2, 2): (-2, -2) has dy^2 + dx^2 = 8 > 4, so it is outside the disc
    out = class_shares(lulc, None, 2, 2)
    assert out[1, 2, 2] == 0
    assert out[1, 1, 1] > 0


def test_class_shares_nodata_and_invalid():
    lulc = np.array([[255, 1, 9], [0, 2, 2], [255, 255, 255]], np.uint8)
    out = class_shares(lulc, 255, 2, 1)
    # centre (1, 1): up 1, left 0 (invalid), right 2, down 255, self 2 -> valid 1, 2, 2
    np.testing.assert_allclose(out[:, 1, 1], [1 / 3, 2 / 3])
    # (2, 1) sees up 2 only valid; (2, 2) sees up 2
    np.testing.assert_allclose(out[:, 2, 1], [0, 1])
    # (2, 0) sees no valid cell, so it is nodata
    assert out[0, 2, 0] == NBHD_NODATA and out[1, 2, 0] == NBHD_NODATA
    only = np.full((3, 3), 255, np.uint8)
    out2 = class_shares(only, 255, 2, 1)
    assert (out2 == NBHD_NODATA).all()


def test_class_shares_sum_to_one():
    rng = np.random.default_rng(0)
    lulc = rng.integers(1, 5, (12, 9)).astype(np.uint8)
    out = class_shares(lulc, None, 4, 3)
    np.testing.assert_allclose(out.sum(axis=0), 1, atol=1e-5)


@pytest.fixture
def setup(make_tif, tmp_path):
    rng = np.random.default_rng(1)
    t0 = rng.integers(1, 4, (10, 10)).astype(np.uint8)
    t1 = rng.integers(1, 4, (10, 10)).astype(np.uint8)
    make_tif("drv/a.tif", rng.random((10, 10)).astype(np.float32), nodata=-9999)
    make_tif("drv/b.tif", rng.random((10, 10)).astype(np.float32), nodata=-9999)
    return make_tif("t0.tif", t0, nodata=255), make_tif("t1.tif", t1, nodata=255), tmp_path / "drv", t0, t1


def test_prepare_writes_drivers_and_predict(setup, tmp_path):
    t0, t1, drv, a0, a1 = setup
    folder = tmp_path / "nb"
    d, future = prepare_neighbourhood_drivers(drv, t0, t1, [100, 300], 3, folder)
    assert d == folder / "drivers"
    names = sorted(p.name for p in d.iterdir())
    assert len(names) == 2 + 6
    assert "a.tif" in names and nbhd_name(300, 3) in names
    assert set(future) == {nbhd_name(r, k) for r in (100, 300) for k in (1, 2, 3)}
    assert not (tmp_path / "nb.tmp").exists()
    r = read_raster(d / nbhd_name(100, 2))
    assert r.dtype == "float32" and r.nodata == NBHD_NODATA
    np.testing.assert_allclose(r.data, class_shares(a0, 255, 3, 1)[1])
    p = read_raster(future[nbhd_name(100, 2)])
    np.testing.assert_allclose(p.data, class_shares(a1, 255, 3, 1)[1])
    assert future[nbhd_name(100, 2)].parent == folder / "predict"


def test_prepare_reuses_existing_folder(setup, tmp_path):
    t0, t1, drv, *_ = setup
    folder = tmp_path / "nb"
    d, f = prepare_neighbourhood_drivers(drv, t0, t1, [100], 3, folder)
    mtime = (d / nbhd_name(100, 1)).stat().st_mtime_ns
    d2, f2 = prepare_neighbourhood_drivers(drv, t0, t1, [100], 3, folder)
    assert (d2, f2) == (d, f)
    assert (d / nbhd_name(100, 1)).stat().st_mtime_ns == mtime


def test_prepare_name_clash(setup, tmp_path, make_tif):
    t0, t1, drv, *_ = setup
    make_tif("drv/" + nbhd_name(100, 1), np.zeros((10, 10), np.float32))
    with pytest.raises(ValueError):
        prepare_neighbourhood_drivers(drv, t0, t1, [100], 3, tmp_path / "nb")
