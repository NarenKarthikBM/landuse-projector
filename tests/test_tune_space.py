import numpy as np

from landuse_projector import ExperimentConfig
from landuse_projector.tune.space import default_space, perturb, sample, to_overrides


def _in_bounds(space, point):
    for p in space:
        v = point[p.key]
        if p.kind == "choice":
            assert v in p.choices
        else:
            assert p.low <= v <= p.high
            if p.kind == "int":
                assert isinstance(v, int)


def test_default_space_contents():
    space = default_space(5, tune_potential=False)
    keys = [p.key for p in space]
    assert len(space) == 4 + 5
    assert "allocation.neighbor_weights[4]" in keys
    assert not any(k.startswith("potential.") for k in keys)


def test_default_space_with_potential():
    space = {p.key: p for p in default_space(5, tune_potential=True)}
    assert len(space) == 11
    assert (space["potential.n_trees"].kind, space["potential.n_trees"].low,
            space["potential.n_trees"].high) == ("int", 10, 100)
    assert space["potential.sample_rate"].log


def test_sample_within_bounds_and_seeded():
    space = default_space(5, tune_potential=True)
    a = [sample(space, np.random.default_rng(3)) for _ in range(2)]
    assert a[0] == a[1]
    rng = np.random.default_rng(0)
    pts = [sample(space, rng) for _ in range(200)]
    for pt in pts:
        _in_bounds(space, pt)
    med = np.median([pt["allocation.expansion_coef"] for pt in pts])
    assert 0.03 < med < 0.3          # geometric mean of [0.01, 1] is 0.1


def test_perturb_stays_in_bounds_and_moves():
    space = default_space(5, tune_potential=True)
    rng = np.random.default_rng(1)
    mid = sample(space, rng)
    for _ in range(100):
        new = perturb(space, mid, rng)
        _in_bounds(space, new)
        assert new.keys() == mid.keys()
        assert any(new[k] != mid[k] for k in mid)


def test_to_overrides_nested_and_lists(tiny_experiment):
    base = ExperimentConfig.from_yaml(tiny_experiment)
    ov = to_overrides({"allocation.decay": 0.7, "allocation.neighbor_weights[1]": 0.3}, base)
    assert ov == {"allocation": {"decay": 0.7,
                                 "neighbor_weights": [1.0, 0.3, 0.26, 0.06, 0.52]}}
    assert base.with_changes(ov).allocation.decay == 0.7
