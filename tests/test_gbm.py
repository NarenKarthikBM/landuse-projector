import numpy as np

from landuse_projector.potential.gbm import BoostedModel


def _separable(n=400, seed=0):
    X = np.random.default_rng(seed).random((n, 3))
    return X, (X[:, 0] > 0.5).astype(np.int64)


def test_separable_data():
    X, y = _separable()
    p = BoostedModel(50, 3, seed=1).fit(X, y).predict_share(X)
    assert (p[y == 1] > 0.9).all() and (p[y == 0] < 0.1).all()


def test_deterministic_given_seed():
    X, y = _separable()
    a = BoostedModel(20, 2, seed=5).fit(X, y).predict_share(X)
    b = BoostedModel(20, 2, seed=5).fit(X, y).predict_share(X)
    assert np.array_equal(a, b)


def test_single_class_is_constant():
    X, _ = _separable(50)
    for label in (0, 1):
        m = BoostedModel(10, 3, seed=1).fit(X, np.full(50, label))
        assert (m.predict_share(X) == float(label)).all()
        assert m.rmse == 0.0


def test_oob_rmse_is_nan_and_rmse_finite():
    X, y = _separable()
    m = BoostedModel(20, 3, seed=1).fit(X, y)
    assert np.isnan(m.oob_rmse) and np.isfinite(m.rmse) and 0.0 <= m.rmse < 0.5
