import numpy as np
import pytest

from landuse_projector.potential.forest import HardVoteForest, round_half_up


def _data():
    X = np.random.default_rng(0).random((200, 3))
    y = (X[:, 0] > 0.5).astype(int)
    return X, y


def test_round_half_up_is_alglib_round():
    assert round_half_up(132.5) == 133
    assert round_half_up(2.5) == 3
    assert round_half_up(2.4999) == 2
    assert round_half_up(0.66 * 200) == 132


def test_forest_vote_share_grid_and_subsample():
    X, y = _data()
    f = HardVoteForest(10, 2, seed=1).fit(X, y)
    share = f.predict_share(X)
    assert np.allclose(share * 10, np.round(share * 10))
    assert all(len(s) == 132 and len(set(s)) == 132 for s in f.subsets)   # round(0.66*200), no repeats
    assert 0 <= f.rmse < f.oob_rmse <= 1


def test_forest_deterministic():
    X, y = _data()
    a = HardVoteForest(10, 2, seed=7).fit(X, y)
    b = HardVoteForest(10, 2, seed=7).fit(X, y)
    c = HardVoteForest(10, 2, seed=8).fit(X, y)
    assert np.array_equal(a.predict_share(X), b.predict_share(X))
    assert a.rmse == b.rmse and a.oob_rmse == b.oob_rmse
    assert any(not np.array_equal(s, t) for s, t in zip(a.subsets, c.subsets, strict=False))


def test_forest_single_class_predicts_that_class():
    X, _ = _data()
    f = HardVoteForest(5, 3, seed=0).fit(X, np.zeros(200, int))
    assert (f.predict_share(X) == 0).all()
    assert f.rmse == 0
    f1 = HardVoteForest(5, 3, seed=0).fit(X, np.ones(200, int))
    assert (f1.predict_share(X) == 1).all()


def test_forest_mtry_clamped_to_features():
    X, y = _data()
    f = HardVoteForest(3, 99, seed=0).fit(X, y)
    assert all(t.max_features == 3 for t in f.trees)


def test_rmse_matches_alglib_formula():
    X, y = _data()
    f = HardVoteForest(8, 2, seed=3).fit(X, y)
    votes = np.stack([t.predict(X) for t in f.trees]).astype(float)   # (T, N)
    p1 = votes.mean(axis=0)
    assert f.rmse == pytest.approx(np.sqrt(np.mean((p1 - y) ** 2)))
    seen = np.zeros((8, 200), bool)
    for t, s in enumerate(f.subsets):
        seen[t, s] = True
    err = 0.0
    for i in range(200):
        oob = ~seen[:, i]
        if oob.any():
            q1 = votes[oob, i].mean()
            q = np.array([1 - q1, q1])
        else:
            q = np.zeros(2)
        err += ((q - np.array([y[i] == 0, y[i] == 1], float)) ** 2).sum()
    assert f.oob_rmse == pytest.approx(np.sqrt(err / 400))


def test_never_oob_point_counts_error_one():
    # One row, one tree: the row is always in the subsample, so OOB p = (0, 0).
    f = HardVoteForest(1, 1, seed=0).fit(np.array([[0.5]]), np.array([1]))
    assert f.rmse == 0
    assert f.oob_rmse == pytest.approx(np.sqrt(1 / 2))


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError):
        HardVoteForest(5, 1, seed=0).fit(np.zeros((0, 2)), np.zeros(0, int))
    with pytest.raises(ValueError):
        HardVoteForest(5, 0, seed=0).fit(np.zeros((3, 2)), np.zeros(3, int))


def test_forest_threads_give_identical_result():
    X, y = _data()
    a = HardVoteForest(12, 2, seed=7, threads=1).fit(X, y)
    b = HardVoteForest(12, 2, seed=7, threads=8).fit(X, y)
    assert np.array_equal(a.predict_share(X), b.predict_share(X))
    assert a.rmse == b.rmse and a.oob_rmse == b.oob_rmse
    assert all(np.array_equal(s, t) for s, t in zip(a.subsets, b.subsets, strict=False))
    with pytest.raises(ValueError, match="threads"):
        HardVoteForest(3, 1, seed=0, threads=0)
