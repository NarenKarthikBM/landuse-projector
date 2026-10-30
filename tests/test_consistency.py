"""Map-error floor from reverting change (A->B->A)."""
import math
from dataclasses import asdict

import numpy as np
import pytest

from landuse_projector.evaluate.consistency import reversion, reversion_from_paths
from landuse_projector.io.raster import Grid, write_raster


def test_reversion_counts_back_and_forth():
    m0 = np.array([[1, 1, 2, 3]], np.uint8)
    m1 = np.array([[2, 2, 2, 1]], np.uint8)   # cells 0,1 gain 2; cell 3 gains 1
    m2 = np.array([[1, 2, 2, 1]], np.uint8)   # cell 0 reverts
    r = reversion([m0, m1, m2], 3, None)
    assert (r.changed, r.reverted) == (3, 1)
    assert r.share == pytest.approx(1 / 3)
    assert r.per_class[2] == {"gained": 2, "reverted": 1, "share": 0.5}
    assert r.per_class[1]["reverted"] == 0
    assert math.isnan(r.per_class[3]["share"])
    assert set(asdict(r)) == {"per_class", "reverted", "changed", "share"}


def test_needs_three_maps():
    m = np.ones((2, 2), np.uint8)
    with pytest.raises(ValueError, match="needs three or more dated maps"):
        reversion([m, m], 3, None)


def test_four_maps_sum_two_triples():
    a = np.array([[1, 1]], np.uint8)
    b = np.array([[2, 2]], np.uint8)
    r = reversion([a, b, a, b], 2, None)
    # triple 1 (a,b,a): both cells gain 2 and revert; triple 2 (b,a,b): both
    # gain 1 and revert
    assert (r.changed, r.reverted) == (4, 4)
    assert r.per_class[1] == {"gained": 2, "reverted": 2, "share": 1.0}


def test_no_change_gives_nan_share():
    m = np.ones((2, 2), np.uint8)
    r = reversion([m, m, m], 2, None)
    assert r.changed == 0 and math.isnan(r.share)


def test_nodata_and_out_of_range_cells_skipped():
    m0 = np.array([[1, 1, 1, 0]], np.uint8)
    m1 = np.array([[2, 2, 2, 2]], np.uint8)
    m2 = np.array([[1, 255, 2, 1]], np.uint8)
    r = reversion([m0, m1, m2], 2, -1.0)   # Byte: -1 -> 255
    assert (r.changed, r.reverted) == (2, 1)  # cell1 nodata, cell3 code 0 skipped


def test_reversion_from_paths(tmp_path):
    from affine import Affine
    g = Grid(4, 1, Affine(30, 0, 0, 0, -30, 0), None)
    ms = [np.array([[1, 1, 2, 3]], np.uint8), np.array([[2, 2, 2, 1]], np.uint8),
          np.array([[1, 2, 2, 1]], np.uint8)]
    paths = [write_raster(tmp_path / f"m{i}.tif", m, g, "uint8", 255) for i, m in enumerate(ms)]
    r = reversion_from_paths(paths, 3)
    assert (r.changed, r.reverted) == (3, 1)
    g2 = Grid(4, 1, Affine(10, 0, 0, 0, -10, 0), None)
    bad = write_raster(tmp_path / "bad.tif", ms[2], g2, "uint8", 255)
    with pytest.raises(ValueError, match="bad.tif"):
        reversion_from_paths([paths[0], paths[1], bad], 3)
