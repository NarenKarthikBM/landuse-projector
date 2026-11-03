import numpy as np
import pytest

from landuse_projector.allocate.kernels import (
    KernelConfig,
    cars_iteration,
    count_blocked,
    neighbour_counts,
    peak_flag,
    roulette,
)


def _cfg(**kw):
    base = dict(n=3, theta=0.0, mu=0.1, seed_cap=0.0, iteration=5, free_after=1, dev_type=0,
                dev_weight=0.0, lulc_min=1, lulc_max=2, lulc_nodata=255, has_policy=False,
                policy_nodata=-1, uniform15=True, normal_sd=0.001, ring8=False, rng_seed=1)
    base.update(kw)
    return KernelConfig(**base)


def test_neighbour_counts_centre_excluded_and_edges_skipped():
    cur = np.array([[1, 2, 2], [2, 1, 1], [1, 1, 2]], np.uint8)
    out = np.zeros(2, np.int64)
    neighbour_counts(cur, 1, 1, 3, 2, out)
    assert out.tolist() == [4, 4]
    neighbour_counts(cur, 0, 0, 3, 2, out)
    assert out.tolist() == [1, 2]
    neighbour_counts(cur, 0, 0, 5, 2, out)
    assert out.tolist() == [4, 4]


def test_neighbour_counts_ignore_values_outside_classes():
    cur = np.array([[0, 255, 1], [1, 1, 1], [1, 1, 1]], np.uint8)
    out = np.zeros(2, np.int64)
    neighbour_counts(cur, 1, 1, 3, 2, out)
    assert out.tolist() == [6, 0]


def test_peak_flag_ring_and_border():
    P = np.zeros((5, 5))
    P[2, 2] = 1.0
    assert peak_flag(P, 2, 2, 3, False)
    assert peak_flag(P, 2, 2, 3, True)
    P[1, 1] = 1.0                       # tie is not strictly greater
    assert not peak_flag(P, 2, 2, 3, False)
    P2 = np.zeros((5, 5))
    P2[0, 2] = 1.0
    assert not peak_flag(P2, 0, 2, 3, False)    # border cell never seeds


def test_peak_flag_first8_of_window_for_n5():
    P = np.zeros((7, 7))
    P[3, 3] = 1.0
    P[3, 4] = 5.0                        # right neighbour is not in the first 8 cells for n = 5
    assert peak_flag(P, 3, 3, 5, False)
    assert not peak_flag(P, 3, 3, 5, True)
    P[3, 4] = 0.0
    P[1, 5] = 5.0                        # two rows above, in the first 8
    assert not peak_flag(P, 3, 3, 5, False)
    assert peak_flag(P, 3, 3, 5, True)
    # n = 5 needs row r - 2 inside the raster
    Q = np.zeros((7, 7))
    Q[1, 3] = 1.0
    assert not peak_flag(Q, 1, 3, 5, False)
    assert peak_flag(Q, 1, 3, 5, True)


def test_roulette():
    op = np.array([1.0, 1.0, 2.0])
    assert roulette(op, 0.0) == 1
    assert roulette(op, 0.25) == 2       # running sum must exceed u
    assert roulette(op, 0.3) == 2
    assert roulette(op, 0.6) == 3
    assert roulette(op, 1.0) == 0
    assert roulette(np.zeros(3), 0.1) == 0
    assert roulette(np.array([np.nan, 1.0]), 0.1) == 0


def _state(cur, N):
    H, W = cur.shape
    counts = np.bincount(cur.ravel(), minlength=N + 1)[1:N + 1].astype(np.int64)
    return dict(nxt=np.zeros_like(cur), prob_nodata=np.zeros((H, W), bool),
                policy=np.ones((H, W), np.uint8), counts=counts,
                seeds_used=np.zeros(1, np.int64), tally=np.zeros((N, N), np.int64),
                D=np.ones(N), w=np.ones(N), TM=np.ones((N, N), np.float32))


def test_iteration_converts_and_books():
    rng = np.random.default_rng(0)
    cur = np.where(rng.random((20, 20)) < 0.5, 1, 2).astype(np.uint8)
    N = 2
    s = _state(cur, N)
    P = np.empty((N, 20, 20))
    P[0], P[1] = 0.0, 1.0
    demand = np.array([0, 400], np.int64)
    gap0 = demand - s["counts"]
    start = s["counts"].copy()
    cars_iteration(cur, s["nxt"], P, s["prob_nodata"], s["policy"], s["counts"], demand, gap0,
                   s["D"], s["w"], s["TM"], s["seeds_used"], s["tally"], _cfg())
    nxt = s["nxt"]
    assert (nxt[cur == 2] == 2).all()
    moved = int(((cur == 1) & (nxt == 2)).sum())
    assert moved > 0
    assert s["tally"][0, 1] == moved and s["tally"][1, 0] == 0
    assert s["counts"].tolist() == [start[0] - moved, start[1] + moved]
    assert np.bincount(nxt.ravel(), minlength=3)[1:].tolist() == s["counts"].tolist()


def test_iteration_frozen_cells():
    cur = np.ones((10, 10), np.uint8)
    cur[5, 5] = 2
    cur[0, 0] = 0                          # outside the class range
    N = 2
    s = _state(cur, N)
    P = np.empty((N, 10, 10))
    P[0], P[1] = 0.0, 1.0
    s["prob_nodata"][:, -1] = True
    s["policy"][:5] = 0
    demand = np.array([0, 100], np.int64)
    gap0 = demand - s["counts"]
    cars_iteration(cur, s["nxt"], P, s["prob_nodata"], s["policy"], s["counts"], demand, gap0,
                   s["D"], s["w"], s["TM"], s["seeds_used"], s["tally"],
                   _cfg(has_policy=True, policy_nodata=255))
    nxt = s["nxt"]
    assert nxt[0, 0] == 255
    assert (nxt[:, -1] == cur[:, -1]).all()
    assert (nxt[1:5] == cur[1:5]).all() and (nxt[0, 1:] == cur[0, 1:]).all()
    assert (nxt[5:, :-1] != cur[5:, :-1]).any()


def test_iteration_respects_matrix_and_met_demand():
    cur = np.ones((10, 10), np.uint8)
    cur[4:6, 4:6] = 2
    N = 2
    P = np.ones((N, 10, 10))
    for TM, demand in ((np.array([[1, 0], [0, 1]], np.float32), np.array([0, 100])),
                       (np.ones((2, 2), np.float32), np.array([96, 4]))):
        s = _state(cur, N)
        demand = demand.astype(np.int64)
        cars_iteration(cur, s["nxt"], P, s["prob_nodata"], s["policy"], s["counts"], demand,
                       demand - s["counts"], s["D"], s["w"], TM, s["seeds_used"], s["tally"],
                       _cfg())
        assert (s["nxt"] == cur).all()


def test_iteration_direction_rule_in_free_iterations():
    rng = np.random.default_rng(3)
    cur = np.where(rng.random((20, 20)) < 0.5, 1, 2).astype(np.uint8)
    N = 2
    s = _state(cur, N)
    P = np.full((N, 20, 20), 1.0)
    demand = s["counts"].copy()
    demand[1] += 50
    demand[0] -= 50
    gap0 = demand - s["counts"]
    cars_iteration(cur, s["nxt"], P, s["prob_nodata"], s["policy"], s["counts"], demand, gap0,
                   s["D"], s["w"], s["TM"], s["seeds_used"], s["tally"], _cfg(iteration=0))
    assert s["tally"][1, 0] == 0 and s["tally"][0, 1] > 0


def test_iteration_same_seed_same_result_and_seed_cap():
    cur = np.ones((30, 30), np.uint8)
    N = 2
    rng = np.random.default_rng(9)
    P = np.empty((N, 30, 30))
    P[0] = 0.0
    P[1] = rng.random((30, 30))
    outs = []
    for _ in range(2):
        s = _state(cur, N)
        demand = np.array([800, 100], np.int64)
        cars_iteration(cur, s["nxt"], P, s["prob_nodata"], s["policy"], s["counts"], demand,
                       demand - s["counts"], s["D"], s["w"], s["TM"], s["seeds_used"], s["tally"],
                       _cfg(theta=0.0, seed_cap=3.0))
        outs.append((s["nxt"].copy(), int(s["seeds_used"][0])))
    assert np.array_equal(outs[0][0], outs[1][0])
    assert outs[0][1] == 3                 # the cap stops further seeds
    assert 0 < int((outs[0][0] == 2).sum()) <= 3


@pytest.mark.parametrize("u15", [True, False])
def test_iteration_zone_term(u15):
    cur = np.ones((10, 10), np.uint8)
    N = 2
    s = _state(cur, N)
    s["policy"][:] = 2
    P = np.empty((N, 10, 10))
    P[0] = 0.0
    P[1] = 0.5
    demand = np.array([0, 100], np.int64)
    # theta 0.9 blocks acceptance, but zone cells with c = z accept anyway
    cars_iteration(cur, s["nxt"], P, s["prob_nodata"], s["policy"], s["counts"], demand,
                   demand - s["counts"], s["D"], s["w"], s["TM"], s["seeds_used"], s["tally"],
                   _cfg(theta=0.9, dev_type=2, dev_weight=1.0, has_policy=True, uniform15=u15))
    assert (s["nxt"] == 2).sum() > 0


def test_count_blocked_freeze_and_trade():
    counts = np.array([10, 5, 7], np.int64)
    demand = np.array([10, 8, 6], np.int64)
    # class 1 is at its target: freeze blocks every loss, trade allows one to class 2 (below)
    assert count_blocked(counts, demand, 1, 2, False)
    assert not count_blocked(counts, demand, 1, 2, True)
    # no class may receive once at its target, with either rule
    assert count_blocked(counts, demand, 2, 1, True)
    # a class at or below its target may not give to one above its target under trade
    assert count_blocked(counts, demand, 1, 3, True)
    assert count_blocked(counts, demand, 2, 3, True)
    assert not count_blocked(counts, demand, 2, 3, False)
    # a class above its target gives as usual, also to another class above its target
    over = np.array([12, 9, 7], np.int64)
    assert not count_blocked(over, demand, 1, 3, True)


def test_iteration_trade_unfreezes_a_class_at_target():
    # class 1 is exactly at its target; class 2 is short and can only grow from class 1
    cur = np.ones((10, 10), np.uint8)
    cur[4:6, 4:6] = 2
    N = 2
    P = np.full((N, 10, 10), 0.99)
    demand = np.array([96, 10], np.int64)
    for trade in (False, True):
        s = _state(cur, N)
        cars_iteration(cur, s["nxt"], P, s["prob_nodata"], s["policy"], s["counts"], demand,
                       demand - s["counts"], s["D"], s["w"], s["TM"], s["seeds_used"], s["tally"],
                       _cfg(theta=0.0, trade=trade))
        grew = int((s["nxt"] == 2).sum()) > 4
        assert grew == trade
