import numpy as np
import pytest
from conftest import ListStream

from landuse_projector.potential.sampling import balance_rows, draw_int30, sample_map
from landuse_projector.rng import make_stream


def _map(seed=0, h=200, w=200):
    rng = np.random.default_rng(seed)
    m = rng.integers(1, 5, (h, w)).astype(np.uint8)
    m[:10] = 255
    return m


def test_sample_rate():
    m = _map()
    valid = int((m != 255).sum())
    rate = 0.05
    s = sample_map(m, 255, rate, make_stream("pcg64", 1))
    n = s.rows.size
    sd = np.sqrt(valid * rate * (1 - rate))
    assert abs(n - rate * valid) < 5 * sd
    assert s.k_max == 4
    assert s.bg_rows.size == 0 and s.bg_cols.size == 0
    assert np.all(m[s.rows, s.cols] == s.values)
    assert set(np.unique(s.values)) <= {1, 2, 3, 4}
    for k in range(1, 5):
        assert s.totals[k] == int((m == k).sum())
        assert s.sampled[k] == int((s.values == k).sum())


def test_sample_all_or_nothing():
    m = np.array([[0, 1, 2], [255, 3, 0]], np.uint8)
    s = sample_map(m, 255, 0.5, ListStream([0.0] * 100))
    assert sorted(s.values.tolist()) == [1, 2, 3]
    assert s.bg_rows.size == 2           # 0 cells join the pool, never samples
    assert s.k_max == 3
    s = sample_map(m, 255, 0.5, ListStream([1.0] * 100))
    assert s.rows.size == 0 and s.bg_rows.size == 0
    assert s.totals[1:].tolist() == [1, 1, 1]
    assert s.sampled[1:].tolist() == [0, 0, 0]


def test_sample_uint8_nodata_low_byte_and_all_nodata():
    m = np.array([[255, 2], [1, 255]], np.uint8)
    s = sample_map(m, -1, 1.0, ListStream([0.0] * 100))   # -1 reduces to 255
    assert sorted(s.values.tolist()) == [1, 2]
    s = sample_map(np.full((3, 3), 7, np.uint8), 7, 0.5, ListStream([0.0] * 100))
    assert s.k_max == 0 and s.rows.size == 0


def test_balance_shares():
    stream = make_stream("pcg64", 3)
    n = 20000
    pos = np.zeros(n, bool)
    pos[: n // 2] = True
    # negatives / positives >= 0.3: about 10 % of positives replaced
    idx = balance_rows(pos, n // 2, 50, stream)
    assert idx.shape == (n,)
    assert np.all(idx[~pos] == -1)
    share = (idx[pos] >= 0).mean()
    assert abs(share - 0.1) < 0.02
    assert idx[idx >= 0].min() >= 0 and idx.max() < 50
    # below 0.3: about half replaced
    idx = balance_rows(pos, int(0.2 * n / 2), 50, stream)
    share = (idx[pos] >= 0).mean()
    assert abs(share - 0.5) < 0.03


def test_balance_empty_pool_draws_nothing():
    idx = balance_rows(np.array([True, False, True]), 1, 0, ListStream([]))
    assert idx.tolist() == [-1, -1, -1]


@pytest.mark.parametrize("ratio_neg,expect", [(3, 0.1), (2, 0.5)])
def test_balance_threshold(ratio_neg, expect):
    # 10 positives; 3 negatives gives 0.3 (p 0.1), 2 gives 0.2 (p 0.5)
    pos = np.array([True] * 10)
    u = expect - 1e-9
    idx = balance_rows(pos, ratio_neg, 4, ListStream([u] * 10 + [0.0] * 10 + [0.99] * 100))
    assert np.all(idx >= 0)
    u = expect + 1e-9
    idx = balance_rows(pos, ratio_neg, 4, ListStream([u] * 10 + [0.0] * 100))
    assert np.all(idx == -1)


def test_draw_int30_exact_on_grid():
    k = np.array([0, 1, 12345, 32767])
    u = (k / 32767).tolist()
    got = draw_int30(ListStream(u + u[::-1]), 4)
    assert got.tolist() == (k * 32768 + k[::-1]).tolist()


def test_balance_pool_index_reaches_large_pools():
    pool = 100_000
    pos = np.ones(200_000, bool)                 # no negatives: p = 0.5
    idx = balance_rows(pos, 0, pool, make_stream("pcg64", 9))
    picked = idx[idx >= 0]
    assert idx.max() < pool and picked.min() >= 0
    assert (picked >= 32768).mean() > 0.6       # far beyond one 15-bit draw
    counts = np.bincount(picked * 10 // pool, minlength=10)
    assert np.all(np.abs(counts / picked.size - 0.1) < 0.005)
    assert np.unique(picked).size > 60_000      # about 63 % of 100 000 for 100 000 picks
    # the top of a 30-bit draw maps to the last pool index
    one = balance_rows(np.array([True]), 0, pool, ListStream([0.0, 1.0, 1.0]))
    assert one.tolist() == [pool - 1]
