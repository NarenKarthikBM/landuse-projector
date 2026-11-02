import numpy as np
import pytest

from landuse_projector.allocate.inertia import InertiaParams, run_inertia_ca, update_inertia
from landuse_projector.io.raster import read_raster

H = W = 20


def _params(n=2, **kw):
    base = dict(neighborhood_weights=[1.0] * n, transition_matrix=[[1] * n for _ in range(n)],
                demand=[[0] * n], seed=1)
    base.update(kw)
    return InertiaParams(**base)


def _two_class(make_tif, block=6, p1=0.5, p2=0.5):
    """A 20 x 20 map of class 1 with a class-2 block in the middle."""
    m = np.ones((H, W), np.uint8)
    lo = H // 2 - block // 2
    m[lo:lo + block, lo:lo + block] = 2
    start = make_tif("start.tif", m, nodata=255)
    pots = [make_tif(f"pot_{k}.tif", np.full((H, W), p), nodata=-9999.0, dtype="float64")
            for k, p in ((1, p1), (2, p2))]
    return start, pots, m


def _counts(a, n):
    return np.bincount(a.ravel(), minlength=n + 1)[1:n + 1].tolist()


# The inertia rule

def test_inertia_kept_when_gap_does_not_widen():
    out = update_inertia(np.ones(3), np.array([10, -10, 0]), np.array([4, -4, 0]))
    assert out.tolist() == [1.0, 1.0, 1.0]


def test_inertia_grows_below_demand_and_shrinks_above_demand_when_gap_widens():
    out = update_inertia(np.array([1.0, 2.0]), np.array([10, -10]), np.array([20, -40]))
    assert out == pytest.approx([2.0, 0.5])      # 1 x 20/10; 2 x -10/-40


def test_inertia_kept_when_the_gap_changes_sign():
    out = update_inertia(np.ones(2), np.array([5, -5]), np.array([-20, 20]))
    assert out.tolist() == [1.0, 1.0]


# Params

@pytest.mark.parametrize("kw", [dict(neighborhood=4), dict(neighborhood=1), dict(max_iterations=0),
                                dict(guard="none"),
                                dict(conversion_cost=[[0, 2], [0, 0]]),
                                dict(conversion_cost=[[0, 0, 0]])])
def test_params_validation(kw):
    with pytest.raises(ValueError):
        _params(**kw)


# The allocation

def test_meets_demand_and_keeps_the_total(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    c0 = _counts(m, 2)
    demand = [c0[0] - 20, c0[1] + 20]
    res = run_inertia_ca(start, pots, tmp_path / "out", _params(demand=[demand]))
    st = res.stages[0]
    assert st.stop_reason == "deviation_zero"
    sim = read_raster(st.path).data
    assert _counts(sim, 2) == demand
    assert st.tally[0, 1] >= 20
    assert len(res.inertia) == 1 and len(res.inertia[0]) == 2


def test_same_seed_same_map_other_seed_differs(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    c0 = _counts(m, 2)
    demand = [[c0[0] - 30, c0[1] + 30]]
    a = read_raster(run_inertia_ca(start, pots, tmp_path / "a", _params(demand=demand, seed=3))
                    .stages[0].path).data
    b = read_raster(run_inertia_ca(start, pots, tmp_path / "b", _params(demand=demand, seed=3))
                    .stages[0].path).data
    c = read_raster(run_inertia_ca(start, pots, tmp_path / "c", _params(demand=demand, seed=4))
                    .stages[0].path).data
    assert (a == b).all()
    assert (a != c).any()


def test_growth_follows_the_neighbourhood(make_tif, tmp_path):
    """New class-2 cells touch the existing block: Omega is 0 away from class-2 neighbours."""
    start, pots, m = _two_class(make_tif)
    c0 = _counts(m, 2)
    res = run_inertia_ca(start, pots, tmp_path / "out", _params(demand=[[c0[0] - 15, c0[1] + 15]]))
    sim = read_raster(res.stages[0].path).data
    new = np.argwhere((sim == 2) & (m == 1))
    assert new.size
    lo, hi = H // 2 - 3, H // 2 + 3
    assert all(lo - 8 <= r < hi + 8 and lo - 8 <= c < hi + 8 for r, c in new)


def test_transition_matrix_and_cost_block_conversion(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    c0 = _counts(m, 2)
    demand = [[c0[0] - 10, c0[1] + 10]]
    for kw in (dict(transition_matrix=[[1, 0], [1, 1]]),
               dict(conversion_cost=[[0, 1], [0, 0]])):
        with pytest.warns(RuntimeWarning, match="max_iterations"):
            res = run_inertia_ca(start, pots, tmp_path / "out", _params(demand=demand,
                                                                        max_iterations=5, **kw))
        sim = read_raster(res.stages[0].path).data
        assert not ((sim == 2) & (m == 1)).any()      # 1 -> 2 never happens
        assert res.stages[0].tally[0, 1] == 0
        assert res.stages[0].stop_reason == "max_iterations"


def test_restriction_freezes_cells(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    c0 = _counts(m, 2)
    frozen = np.ones((H, W), np.uint8)
    frozen[:, :H // 2] = 0
    restrict = make_tif("restrict.tif", frozen, nodata=255)
    res = run_inertia_ca(start, pots, tmp_path / "out", _params(demand=[[c0[0] - 10, c0[1] + 10]]),
                         constraint_path=restrict)
    sim = read_raster(res.stages[0].path).data
    assert (sim[:, :H // 2] == m[:, :H // 2]).all()


def test_class_at_its_demand_does_not_change(make_tif, tmp_path):
    """Class 3 is asked to stay put; none of its cells change and none are added."""
    m = np.ones((H, W), np.uint8)
    m[5:11, 5:11] = 2
    m[12:16, 12:16] = 3
    start = make_tif("start.tif", m, nodata=255)
    pots = [make_tif(f"pot_{k}.tif", np.full((H, W), 0.5), nodata=-9999.0, dtype="float64")
            for k in (1, 2, 3)]
    c0 = _counts(m, 3)
    res = run_inertia_ca(start, pots, tmp_path / "out",
                         _params(n=3, demand=[[c0[0] - 12, c0[1] + 12, c0[2]]]))
    sim = read_raster(res.stages[0].path).data
    assert ((sim == 3) == (m == 3)).all()


def test_stages_run_in_turn(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    c0 = _counts(m, 2)
    rows = [[c0[0] - 10, c0[1] + 10], [c0[0] - 25, c0[1] + 25]]
    res = run_inertia_ca(start, pots, tmp_path / "out", _params(demand=rows))
    assert [s.counts for s in res.stages] == rows
    assert [s.path.name for s in res.stages] == ["simulated_1.tif", "simulated_2.tif"]


def test_on_iteration_reports_counts(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    c0 = _counts(m, 2)
    seen = []
    run_inertia_ca(start, pots, tmp_path / "out", _params(demand=[[c0[0] - 10, c0[1] + 10]]),
                   on_iteration=lambda s: seen.append((s.iteration, s.deviation)))
    assert seen and seen[-1][1] == 0
    assert [i for i, _ in seen] == list(range(1, len(seen) + 1))


def test_refuses_pair_stack_and_wrong_class_count(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif)
    with pytest.raises(ValueError, match="pair"):
        run_inertia_ca(start, [pots, pots], tmp_path / "out", _params())
    with pytest.raises(ValueError, match="classes are configured"):
        run_inertia_ca(start, pots[:1], tmp_path / "out", _params(n=1))


def _three_class(make_tif):
    """Class 1 background, a class-2 block and a class-3 block touching it; P = 0.5 everywhere."""
    m = np.ones((H, W), np.uint8)
    m[4:12, 4:12] = 2
    m[4:12, 12:18] = 3
    start = make_tif("start.tif", m, nodata=255)
    pots = [make_tif(f"pot_{k}.tif", np.full((H, W), 0.5), nodata=-9999.0, dtype="float64")
            for k in (1, 2, 3)]
    return start, pots, m


@pytest.mark.parametrize("guard", ["start", "direction"])
def test_guards_keep_classes_within_their_start_gap(make_tif, tmp_path, guard):
    """Class 2 grows from class 1; class 3 shrinks. Under both guards no class ever moves past its
    start count in the wrong direction."""
    start, pots, m = _three_class(make_tif)
    c0 = _counts(m, 3)
    demand = [c0[0] - 10, c0[1] + 20, c0[2] - 10]
    seen = []
    res = run_inertia_ca(start, pots, tmp_path / guard, _params(n=3, demand=[demand], guard=guard,
                                                                max_iterations=200),
                         on_iteration=lambda s: seen.append(s.counts))
    assert seen
    for c in seen:
        assert c[1] >= c0[1] and c[0] <= c0[0] and c[2] <= c0[2]
    if guard == "direction":
        # Moves only go towards demand: the gap never widens.
        gaps = [sum(abs(d - v) for d, v in zip(demand, c, strict=True)) for c in seen]
        assert all(b <= a for a, b in zip(gaps, gaps[1:], strict=False))
        assert res.stages[0].tally[1].sum() - res.stages[0].tally[1, 1] == 0   # class 2 never loses
