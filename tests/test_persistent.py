import numpy as np
import pytest

from landuse_projector.io.raster import read_raster
from landuse_projector.prep.persistent import persistent_change, persistent_change_files

A, B, ND = 1, 2, 255


def _run(series, min_years, nodata=ND):
    maps = [np.array([[v]], dtype=np.uint8) for v in series]
    out = persistent_change(maps, nodata, min_years)
    assert len(out) == len(maps) and all(o.dtype == np.uint8 for o in out)
    return [int(o[0, 0]) for o in out]


def test_lasting_change_kept():
    assert _run([A, B, B, B], 2) == [A, B, B, B]


def test_short_change_undone():
    assert _run([A, B, A, A], 2) == [A, A, A, A]


def test_flip_flop_stays():
    assert _run([A, B, A, B], 2) == [A, A, A, A]


def test_tail_change_undone():
    assert _run([A, A, A, B], 2) == [A, A, A, A]


def test_min_years_three():
    assert _run([A, B, B, A, A], 3) == [A, A, A, A, A]
    assert _run([A, B, B, B, A], 3) == [A, B, B, B, B]


def test_nodata_passes_through():
    assert _run([A, ND, B, B], 2) == [A, ND, B, B]
    assert _run([A, B, ND, B], 2) == [A, A, ND, A]


def test_min_years_one_is_identity_and_zero_refused():
    maps = [np.array([[A]], np.uint8), np.array([[B]], np.uint8)]
    out = persistent_change(maps, ND, 1)
    assert all(np.array_equal(o, m) for o, m in zip(out, maps, strict=True))
    assert out[0] is not maps[0]
    with pytest.raises(ValueError):
        persistent_change(maps, ND, 0)


def test_files_roundtrip(make_tif, tmp_path):
    base = np.ones((4, 4), np.uint8)
    m1 = base.copy()
    m1[0, 0] = 2
    m2 = m1.copy()
    m1[1, 1] = 3  # one-map blip
    paths = [make_tif(f"m{i}.tif", m, nodata=255) for i, m in enumerate([base, m1, m2])]
    outs = persistent_change_files(paths, 2, tmp_path / "out")
    assert [p.name for p in outs] == ["m0_persistent.tif", "m1_persistent.tif", "m2_persistent.tif"]
    r0, r1 = read_raster(paths[0]), read_raster(outs[1])
    assert r1.grid.same_as(r0.grid) and r1.nodata == 255 and r1.dtype == r0.dtype
    assert r1.data[0, 0] == 2 and r1.data[1, 1] == 1


def test_files_grid_mismatch_refused(make_tif, tmp_path):
    a = make_tif("a.tif", np.ones((4, 4), np.uint8), nodata=255)
    b = make_tif("b.tif", np.ones((3, 3), np.uint8), nodata=255)
    with pytest.raises(ValueError, match="b.tif"):
        persistent_change_files([a, b], 2, tmp_path / "out")


def test_changed_cells_counts_valid_differences():
    from landuse_projector.prep.persistent import changed_cells
    a = np.array([[1, 1, 255, 1]], np.uint8)
    b = np.array([[2, 1, 2, 255]], np.uint8)
    c = np.array([[2, 3, 2, 255]], np.uint8)
    assert changed_cells([a, b, c], 255) == [1, 1]
    assert changed_cells([a], 255) == []


def test_change_counts_files(make_tif, tmp_path):
    from landuse_projector.prep.persistent import change_counts_files
    base = np.ones((4, 4), np.uint8)
    blip = base.copy()
    blip[0, 0] = 2
    paths = [make_tif(f"c{i}.tif", m, nodata=255) for i, m in enumerate([base, blip, base])]
    outs = persistent_change_files(paths, 2, tmp_path / "o")
    assert change_counts_files(paths) == [1, 1]
    assert change_counts_files(outs) == [0, 0]


def test_leading_nodata_adopts_first_valid_value():
    assert _run([ND, A, B], 2) == [ND, A, A]
    assert _run([ND, A, A], 3) == [ND, A, A]
