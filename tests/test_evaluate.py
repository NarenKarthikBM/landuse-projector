import numpy as np
import pytest
from conftest import ListStream

from landuse_projector.evaluate.fom import change_counts, change_metrics, change_stats, fom, fom_arrays
from landuse_projector.evaluate.kappa import kappa, kappa_arrays
from landuse_projector.evaluate.landscape import landscape_metrics
from landuse_projector.evaluate.transitions import transition_counts


def test_kappa_hand_example():
    sim = np.array([[1, 1], [2, 2]]); truth = np.array([[1, 2], [2, 2]])
    r = kappa_arrays(sim, truth, nodata_sim=255, n=2)
    assert r.matrix.tolist() == [[1, 1], [0, 2]]
    assert r.kappa == pytest.approx(0.5) and r.oa == pytest.approx(0.75)
    assert r.commission.tolist() == pytest.approx([0.5, 0.0])
    assert r.omission.tolist() == pytest.approx([0.0, 1 / 3])
    assert r.producers.tolist() == pytest.approx([1.0, 2 / 3])
    assert r.users.tolist() == pytest.approx([0.5, 1.0])
    assert r.n_samples == 4


def test_kappa_filters_zero_nodata_and_above_n():
    sim = np.array([1, 0, 255, 3, 2]); truth = np.array([1, 1, 1, 1, 0])
    assert kappa_arrays(sim, truth, 255, n=2).n_samples == 1


def test_kappa_negative_nodata_is_masked_to_byte():
    sim = np.array([128, 1]); truth = np.array([1, 1])
    assert kappa_arrays(sim, truth, -128, n=200).n_samples == 1


def test_kappa_sampled_draws_one_per_candidate():
    sim = np.array([1, 2, 0, 2]); truth = np.array([1, 2, 1, 1])
    r = kappa_arrays(sim, truth, None, 2, sampling="sampled", rate=0.5,
                     stream=ListStream([0.1, 0.9, 0.2]))
    assert r.matrix.tolist() == [[1, 0], [1, 0]]


def test_kappa_sampled_strict_less_than():
    sim = np.array([1]); truth = np.array([1])
    r = kappa_arrays(sim, truth, None, 1, sampling="sampled", rate=0.5,
                     stream=ListStream([0.5]))
    assert r.n_samples == 0


def test_kappa_undefined_gives_nan():
    r = kappa_arrays(np.array([0]), np.array([0]), None, 2)
    assert np.isnan(r.kappa) and np.isnan(r.oa)


def test_kappa_from_files(make_tif):
    sim = make_tif("sim.tif", np.array([[1, 1], [2, 255]], dtype="uint8"), nodata=255)
    tru = make_tif("tru.tif", np.array([[1, 2], [2, 2]], dtype="uint8"))
    r = kappa(sim, tru)
    assert r.matrix.tolist() == [[1, 1], [0, 1]] and r.n_samples == 3


def test_fom_hand_example():
    i = np.array([1, 1, 1, 1, 1]); t = np.array([2, 2, 2, 1, 1]); s = np.array([1, 2, 3, 2, 1])
    r = fom_arrays(i, t, s, nodata_initial=255, n=3)
    assert (r.a, r.b, r.c, r.d) == (1, 1, 1, 1)
    assert r.fom == pytest.approx(0.25) and r.producers == pytest.approx(1 / 3)
    assert r.users == pytest.approx(1 / 3)


def test_fom_filters():
    # nodata in any map, initial 0, initial > n all excluded
    i = np.array([255, 1, 1, 0, 3]); t = np.array([2, 255, 2, 2, 2]); s = np.array([2, 2, 255, 2, 2])
    r = fom_arrays(i, t, s, 255, n=2)
    assert (r.a, r.b, r.c, r.d) == (0, 0, 0, 0)
    assert np.isnan(r.fom)


def test_fom_from_files(make_tif):
    i = make_tif("i.tif", np.array([[1, 1], [1, 1]], dtype="uint8"), nodata=255)
    t = make_tif("t.tif", np.array([[2, 2], [1, 1]], dtype="uint8"))
    s = make_tif("s.tif", np.array([[2, 1], [2, 1]], dtype="uint8"))
    r = fom(i, t, s)
    assert (r.a, r.b, r.c, r.d) == (1, 1, 0, 1)


def test_change_metrics_hand_example():
    # cells: 1->2 both (hit 2), 1->2 obs / 1 sim, 1->3 obs / 2 sim, 1 obs / 3 sim, persist
    i = np.array([1, 1, 1, 1, 1]); t = np.array([2, 2, 3, 1, 1]); s = np.array([2, 1, 2, 3, 1])
    c = change_counts(i, t, s, 255, 3)
    assert c.hits.tolist() == [0, 1, 0] and c.union.tolist() == [0, 3, 2]
    assert (c.observed, c.simulated, c.valid) == (3, 3, 5)
    m = change_metrics(c)
    assert list(m) == ["fom_class1", "fom_class2", "fom_class3",
                       "observed_change_pct", "simulated_change_pct"]
    assert np.isnan(m["fom_class1"]) and m["fom_class2"] == pytest.approx(1 / 3)
    assert m["fom_class3"] == 0.0
    assert m["observed_change_pct"] == pytest.approx(60.0)
    assert m["simulated_change_pct"] == pytest.approx(60.0)
    assert int(c.hits.sum()) == fom_arrays(i, t, s, 255, 3).b


def test_change_counts_filters_and_out_of_range_codes():
    # nodata in truth, nodata in sim, initial 0, initial > n: not valid.
    # truth 0 (not nodata): valid and changed, but gains no class.
    i = np.array([1, 1, 0, 3, 1, 1]); t = np.array([255, 2, 2, 2, 0, 1])
    s = np.array([2, 255, 2, 2, 1, 1])
    c = change_counts(i, t, s, 255, 2)
    assert c.valid == 2 and (c.observed, c.simulated) == (1, 0)
    assert c.union.tolist() == [0, 0] and c.hits.tolist() == [0, 0]


def test_change_metrics_empty_is_nan():
    m = change_metrics(change_counts(np.array([255]), np.array([1]), np.array([1]), 255, 2))
    assert all(np.isnan(v) for v in m.values())


def test_change_counts_add():
    i = np.array([1, 1]); t = np.array([2, 1]); s = np.array([2, 2])
    whole = change_counts(i, t, s, 255, 2)
    parts = (change_counts(i[:1], t[:1], s[:1], 255, 2)
             + change_counts(i[1:], t[1:], s[1:], 255, 2))
    assert whole.hits.tolist() == parts.hits.tolist()
    assert whole.union.tolist() == parts.union.tolist()
    assert (whole.observed, whole.simulated, whole.valid) == \
        (parts.observed, parts.simulated, parts.valid)


def test_change_stats_from_files(make_tif):
    i = make_tif("i.tif", np.array([[1, 1], [1, 1]], dtype="uint8"), nodata=255)
    t = make_tif("t.tif", np.array([[2, 2], [1, 1]], dtype="uint8"))
    s = make_tif("s.tif", np.array([[2, 1], [2, 1]], dtype="uint8"))
    m = change_stats(i, t, s)
    assert m["fom_class2"] == pytest.approx(1 / 3)
    assert m["observed_change_pct"] == m["simulated_change_pct"] == pytest.approx(50.0)


def test_kappa_array_negative_values_never_index():
    sim = np.array([-1, 1, 2, -5], dtype=np.int16)
    tru = np.array([1, 1, 2, 2], dtype=np.int16)
    r = kappa_arrays(sim, tru, None, 2)
    assert r.matrix.tolist() == [[1, 0], [0, 1]] and r.n_samples == 2


def test_kappa_and_fom_paths_reject_non_byte(make_tif):
    sim = make_tif("s16.tif", np.array([[1, -1], [2, 2]], dtype="int16"), nodata=-1)
    tru = make_tif("t8.tif", np.array([[1, 2], [2, 2]], dtype="uint8"))
    with pytest.raises(ValueError, match="s16.tif"):
        kappa(sim, tru)
    with pytest.raises(ValueError, match="s16.tif"):
        fom(tru, tru, sim)


def test_transition_counts():
    t = transition_counts(np.array([1, 1, 2, 0]), np.array([1, 2, 2, 1]), 2)
    assert t.tolist() == [[1, 1], [0, 1]]


def test_landscape_metrics_hand_map():
    m = np.array([[1, 1, 2], [1, 2, 2], [3, 3, 2]])
    lm = landscape_metrics(m, [1, 2, 3], cell_area=1.0)
    assert lm[1]["patch_count"] == 1 and lm[3]["mean_patch_area"] == 2.0
    assert lm[2]["largest_patch_index"] == pytest.approx(400 / 9)


def test_landscape_edges_and_diagonal_patches():
    m = np.array([[1, 2], [2, 1]])         # 8-connectivity: the two 1s form one patch
    lm = landscape_metrics(m, [1, 2], cell_area=10000.0)   # 1 ha cells, 100 m side
    assert lm[1]["patch_count"] == 1
    assert lm[1]["edge_density"] == pytest.approx(100.0)
