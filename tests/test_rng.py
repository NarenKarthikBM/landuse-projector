import numpy as np
import pytest

from landuse_projector.rng import Pcg64Uniform15, make_stream


def test_stream_reproducible():
    a = make_stream("pcg64", 5).uniform(1000)
    assert np.array_equal(a, make_stream("pcg64", 5).uniform(1000))
    assert not np.array_equal(a, make_stream("pcg64", 6).uniform(1000))


def test_stream_continues_across_calls():
    s = make_stream("pcg64", 3)
    both = np.concatenate([s.uniform(10), s.uniform(7)])
    assert np.array_equal(both, make_stream("pcg64", 3).uniform(17))


def test_stream_values_on_grid_in_unit_interval():
    u = Pcg64Uniform15(1).uniform(5000)
    assert u.dtype == np.float64 and u.shape == (5000,)
    assert u.min() >= 0.0 and u.max() <= 1.0
    k = u * 32767
    assert np.allclose(k, np.round(k), atol=1e-6)
    assert 0.45 < u.mean() < 0.55


def test_zero_draws_and_unknown_kind():
    assert make_stream("pcg64", 1).uniform(0).shape == (0,)
    with pytest.raises(ValueError):
        make_stream("msvc_rand", 1)
