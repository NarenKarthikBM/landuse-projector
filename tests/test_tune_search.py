import csv
import math

import pytest
import yaml

from landuse_projector.tune.config import TuneConfig
from landuse_projector.tune.objective import TrialResult
from landuse_projector.tune.search import TRIALS_CSV, run_tune

DECAY_ONLY = [{"path": "allocation.decay", "kind": "float", "low": 0.1, "high": 1.0}]


def _cfg(tmp_path, tiny_four_maps, name="tune.yaml", **over):
    exp, maps = tiny_four_maps
    data = {"experiment": str(exp), "period": {"t0": str(maps[0]), "t1": str(maps[1]),
                                               "target": str(maps[2])},
            "holdout": str(maps[3]), "output": str(tmp_path / "tune_out"), "seed": 7}
    data.update(over)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return TuneConfig.from_yaml(path)


def quadratic(base, period, point, repeats, seed, shape_weight, output, index, keep_maps=False,
             churn_weight=0.0):
    score = -(point["allocation.decay"] - 0.6) ** 2
    return TrialResult(index, point, score, score, 0.0, 0.0, repeats, "done", None, 0.0)


def _rows(cfg):
    with open(cfg.output / TRIALS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_random_then_local_counts_and_phases(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=6, n_local=4, top_k=2)
    res = run_tune(cfg, evaluate=quadratic)
    rows = _rows(cfg)
    assert b"\r" not in (cfg.output / TRIALS_CSV).read_bytes()
    assert [r["trial"] for r in rows] == [str(i) for i in range(1, 11)]
    assert [r["phase"] for r in rows] == ["random"] * 6 + ["local"] * 4
    assert list(rows[0])[:11] == ["trial", "phase", "status", "score", "fom_mean", "fom_sd",
                                  "shape_penalty", "churn", "n_done", "seconds", "error"]
    assert list(rows[0])[11:] == [p.key for p in cfg.space_params(5)]
    assert [t.index for t in res.trials] == list(range(1, 11))
    assert res.best is not None and res.best.score == max(t.score for t in res.trials)


def test_trial_seed_is_config_seed_plus_index(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=3, n_local=2, space=DECAY_ONLY)
    seeds = []

    def fake(base, period, point, repeats, seed, *a, **k):
        seeds.append(seed)
        return quadratic(base, period, point, repeats, seed, *a, **k)

    run_tune(cfg, evaluate=fake)
    assert seeds == [8, 9, 10, 11, 12]


def test_local_improves_on_quadratic(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=10, n_local=30, space=DECAY_ONLY)
    res = run_tune(cfg, evaluate=quadratic)
    assert abs(res.best.point["allocation.decay"] - 0.6) < 0.05
    best_random = max(t.score for t in res.trials if t.index <= 10)
    assert res.best.score >= best_random


def test_seeded_reproducible(tiny_four_maps, tmp_path):
    a = _cfg(tmp_path, tiny_four_maps, "a.yaml", n_random=5, n_local=5,
             output=str(tmp_path / "a"))
    b = _cfg(tmp_path, tiny_four_maps, "b.yaml", n_random=5, n_local=5,
             output=str(tmp_path / "b"))
    run_tune(a, evaluate=quadratic)
    run_tune(b, evaluate=quadratic)
    assert (a.output / TRIALS_CSV).read_text() == (b.output / TRIALS_CSV).read_text()


def test_failed_trial_recorded_and_skipped(tiny_four_maps, tmp_path):
    """Review Focus 2: an evaluate that raises is a failed row, never best, and the loop goes on."""
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=12, n_local=8, space=DECAY_ONLY)

    def fake(base, period, point, *a, **k):
        if point["allocation.decay"] > 0.9:
            raise ValueError("decay out of range")
        return quadratic(base, period, point, *a, **k)

    res = run_tune(cfg, evaluate=fake)
    failed = [t for t in res.trials if t.point["allocation.decay"] > 0.9]
    assert failed, "the seed should give at least one decay above 0.9"
    assert len(res.trials) == 20
    for t in failed:
        assert t.status == "failed" and t.score == -math.inf
        assert math.isnan(t.fom_mean) and math.isnan(t.fom_sd) and math.isnan(t.shape_penalty)
        assert t.error == "ValueError: decay out of range"
    assert res.best.status == "done" and res.best.point["allocation.decay"] <= 0.9
    rows = {r["trial"]: r for r in _rows(cfg)}
    for t in failed:
        row = rows[str(t.index)]
        assert row["status"] == "failed" and float(row["score"]) == -math.inf
        assert row["error"] == "ValueError: decay out of range"


def test_all_failed_skips_refinement(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=3, n_local=4, space=DECAY_ONLY)

    def fake(base, period, point, repeats, seed, sw, output, index, keep_maps=False, churn_weight=0.0):
        return TrialResult(index, point, -math.inf, math.nan, math.nan, math.nan, 0,
                           "failed", "boom", 0.0)

    res = run_tune(cfg, evaluate=fake)
    assert len(res.trials) == 3 and res.best is None
    assert any("refinement skipped" in n for n in res.notes)


def test_keyboard_interrupt_propagates(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=3, n_local=0, space=DECAY_ONLY)

    def fake(*a, **k):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_tune(cfg, evaluate=fake)


def test_resume_matches_uninterrupted(tiny_four_maps, tmp_path):
    """Review Focus 3: interrupt at trial 5 (a random trial) and at trial 9 (a local one)."""
    full = _cfg(tmp_path, tiny_four_maps, "full.yaml", n_random=6, n_local=6, top_k=3,
                output=str(tmp_path / "full"))
    run_tune(full, evaluate=quadratic)
    expected = (full.output / TRIALS_CSV).read_text()

    part = _cfg(tmp_path, tiny_four_maps, "part.yaml", n_random=6, n_local=6, top_k=3,
                output=str(tmp_path / "part"))
    calls = []

    def interrupt_at(n):
        def fake(base, period, point, repeats, seed, sw, output, index, keep_maps=False, churn_weight=0.0):
            calls.append(index)
            if index == n:
                raise KeyboardInterrupt
            return quadratic(base, period, point, repeats, seed, sw, output, index)
        return fake

    with pytest.raises(KeyboardInterrupt):
        run_tune(part, evaluate=interrupt_at(5))
    assert len(_rows(part)) == 4
    with pytest.raises(KeyboardInterrupt):
        run_tune(part, evaluate=interrupt_at(9))
    assert len(_rows(part)) == 8
    calls.clear()
    res = run_tune(part, evaluate=quadratic_counting(calls))
    assert calls == [9, 10, 11, 12]
    assert (part.output / TRIALS_CSV).read_text() == expected
    assert [t.index for t in res.trials] == list(range(1, 13))
    assert res.best == run_tune(full, evaluate=quadratic).best


def quadratic_counting(calls):
    def fake(base, period, point, repeats, seed, sw, output, index, keep_maps=False, churn_weight=0.0):
        calls.append(index)
        return quadratic(base, period, point, repeats, seed, sw, output, index)
    return fake


def test_resume_complete_runs_nothing(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=4, n_local=2)
    first = run_tune(cfg, evaluate=quadratic)
    calls = []
    again = run_tune(cfg, evaluate=quadratic_counting(calls))
    assert calls == []
    assert [t.point for t in again.trials] == [t.point for t in first.trials]
    assert [t.score for t in again.trials] == [t.score for t in first.trials]


def test_resume_with_changed_config_refused(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=4, n_local=2, space=DECAY_ONLY)
    run_tune(cfg, evaluate=quadratic)
    changed = _cfg(tmp_path, tiny_four_maps, "changed.yaml", n_random=4, n_local=2,
                   space=[dict(DECAY_ONLY[0], high=0.9)])
    with pytest.raises(ValueError, match=r"does not match this config \(trial 1\); config "
                                         r"changed since the trials were run"):
        run_tune(changed, evaluate=quadratic)


def test_resume_with_changed_space_columns_refused(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=2, n_local=0, space=DECAY_ONLY)
    run_tune(cfg, evaluate=quadratic)
    changed = _cfg(tmp_path, tiny_four_maps, "changed.yaml", n_random=2, n_local=0)
    with pytest.raises(ValueError, match="config changed since the trials were run"):
        run_tune(changed, evaluate=quadratic)


def test_nan_score_recorded_failed(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=3, n_local=0, space=DECAY_ONLY)

    def nan_second(base, period, point, repeats, seed, shape_weight, output, index, keep_maps=False,
             churn_weight=0.0):
        if index == 2:
            return TrialResult(index, point, math.nan, math.nan, math.nan, 0.0, repeats, "done",
                               None, 0.0)
        return quadratic(base, period, point, repeats, seed, shape_weight, output, index)

    res = run_tune(cfg, evaluate=nan_second)
    t2 = res.trials[1]
    assert t2.status == "failed" and t2.score == -math.inf and t2.error == "non-finite score"
    row = _rows(cfg)[1]
    assert row["status"] == "failed" and row["error"] == "non-finite score"
    assert res.best.index != 2


def test_end_to_end_tiny(tiny_four_maps, tmp_path):
    cfg = _cfg(tmp_path, tiny_four_maps, n_random=2, n_local=1, repeats=1)
    res = run_tune(cfg)
    rows = _rows(cfg)
    assert len(rows) == 3 and len(res.trials) == 3
    assert res.best is not None and res.best.status == "done"
    assert math.isfinite(res.best.score)


def test_clear_tune_outputs_only_trials(tmp_path):
    from landuse_projector.tune.search import clear_tune_outputs
    (tmp_path / TRIALS_CSV).write_text("x")
    (tmp_path / "trial_001").mkdir()
    (tmp_path / "trial_001" / "x").write_text("x")
    (tmp_path / "trial_abc").mkdir()
    (tmp_path / "benchmark").mkdir()
    (tmp_path / "TUNE.md").write_text("x")
    clear_tune_outputs(tmp_path)
    assert not (tmp_path / TRIALS_CSV).exists() and not (tmp_path / "trial_001").exists()
    assert (tmp_path / "trial_abc").is_dir() and (tmp_path / "benchmark").is_dir()
    assert (tmp_path / "TUNE.md").exists()
