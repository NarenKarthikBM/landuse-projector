"""Multi-resolution FoM and agreement."""
import numpy as np
import pytest

from landuse_projector.evaluate.fom import fom_arrays
from landuse_projector.evaluate.kappa import kappa_arrays
from landuse_projector.evaluate.multires import multires_agreement, multires_fom


def _maps(shape=(40, 37), seed=0, n=5):
    rng = np.random.default_rng(seed)
    i = rng.integers(1, n + 1, shape).astype(np.uint8)
    t = np.where(rng.random(shape) < 0.2, rng.integers(1, n + 1, shape), i).astype(np.uint8)
    s = np.where(rng.random(shape) < 0.2, rng.integers(1, n + 1, shape), i).astype(np.uint8)
    return i, t, s


def test_factor_one_equals_cell_fom():
    i, t, s = _maps()
    assert multires_fom(i, t, s, 5, 1, None) == fom_arrays(i, t, s, None, 5)


def test_factor_one_equals_cell_fom_with_nodata_and_out_of_range():
    i, t, s = _maps(seed=3)
    i[0, :4] = 0
    t[1, :4] = 0
    s[2, :4] = 9
    assert multires_fom(i, t, s, 5, 1, 0) == fom_arrays(i, t, s, 0, 5)


def test_near_miss_counts_as_hit_when_coarse():
    i = np.ones((2, 2), np.uint8)
    t = i.copy(); t[0, 0] = 5
    s = i.copy(); s[0, 1] = 5
    assert multires_fom(i, t, s, 5, 1, None).fom == 0.0
    r = multires_fom(i, t, s, 5, 2, None)
    assert (r.a, r.b, r.c, r.d, r.fom) == (0, 1, 0, 0, 1.0)


def test_wrong_class_in_block_is_wrong_hit():
    i = np.ones((2, 2), np.uint8)
    t = i.copy(); t[0, 0] = 2
    s = i.copy(); s[0, 1] = 3
    r = multires_fom(i, t, s, 5, 2, None)
    assert (r.a, r.b, r.c, r.d) == (0, 0, 1, 0)


def test_factor_one_agreement_is_overall_accuracy():
    _, t, s = _maps(seed=1)
    assert multires_agreement(s, t, 5, 1, None) == kappa_arrays(s, t, None, 5).oa


def test_agreement_coarse_is_at_least_fine():
    _, t, s = _maps(seed=2)
    assert multires_agreement(s, t, 5, 4, None) >= multires_agreement(s, t, 5, 1, None)
    one = np.ones((4, 4), np.uint8)
    assert multires_agreement(one, one, 5, 4, None) == 1.0


def test_partial_edge_blocks_conserve_counts():
    i, t, s = _maps(shape=(7, 5), seed=4)
    f1 = multires_fom(i, t, s, 5, 1, None)
    f3 = multires_fom(i, t, s, 5, 3, None)
    assert f3.a + f3.b + f3.c + f3.d <= f1.a + f1.b + f1.c + f1.d
    assert f3.a + f3.b + f3.c == f1.a + f1.b + f1.c
    assert f3.b + f3.c + f3.d == f1.b + f1.c + f1.d


def test_nodata_cells_excluded():
    i, t, s = _maps(shape=(9, 8), seed=5)
    i2, t2, s2 = i.copy(), t.copy(), s.copy()
    # a nodata cell in any map drops the cell: compare with the cell made unchanged
    t2[0, 0] = 0
    s2[4, 4] = 0
    i2[8, 7] = 0
    got = multires_fom(i2, t2, s2, 5, 3, 0)
    i3, t3, s3 = i.copy(), t.copy(), s.copy()
    t3[0, 0] = i3[0, 0] = s3[0, 0] = 1
    t3[4, 4] = i3[4, 4] = s3[4, 4] = 1
    t3[8, 7] = i3[8, 7] = s3[8, 7] = 1
    assert got == multires_fom(i3, t3, s3, 5, 3, 0)
    assert multires_agreement(s2, t2, 5, 3, 0) == multires_agreement(
        np.where(t2 == 0, 0, s2), np.where(s2 == 0, 0, t2), 5, 3, 0)


def test_bad_factor_and_shape():
    i, t, s = _maps(shape=(4, 4))
    with pytest.raises(ValueError):
        multires_fom(i, t, s, 5, 0, None)
    with pytest.raises(ValueError):
        multires_agreement(s, t[:2], 5, 2, None)


def test_no_valid_cells_gives_nan_fom():
    z = np.zeros((4, 4), np.uint8)
    r = multires_fom(z, z, z, 5, 2, None)
    assert (r.a, r.b, r.c, r.d) == (0, 0, 0, 0) and np.isnan(r.fom)
