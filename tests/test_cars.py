import warnings
from pathlib import Path

import numpy as np
import pytest

from landuse_projector.allocate import cars
from landuse_projector.allocate.cars import CARSParams, gather_pairs, run_cars
from landuse_projector.io.cars_tmp import read_cars_tmp
from landuse_projector.io.raster import read_raster

ROOT = Path(__file__).resolve().parent.parent
BHOPAL = ROOT / "reference" / "data" / "bhopal"
RUNS = ROOT / "reference" / "runs"
H = W = 20


def _params(n=2, **kw):
    base = dict(neighborhood_weights=[1.0] * n, transition_matrix=[[1] * n for _ in range(n)],
                demand=[[0] * n], seed=1)
    base.update(kw)
    return CARSParams(**base)


def _two_class(make_tif, block=4, p2=1.0, dtype="float64"):
    """A 20 x 20 map of class 1 with a class-2 block in the middle; P_1 = 0, P_2 = p2."""
    m = np.ones((H, W), np.uint8)
    lo = H // 2 - block // 2
    m[lo:lo + block, lo:lo + block] = 2
    start = make_tif("start.tif", m, nodata=255)
    if dtype == "uint8":
        bands = [np.ones((H, W), np.uint8), np.full((H, W), 1 + round(254 * p2), np.uint8)]
        nd = 0
    else:
        bands = [np.zeros((H, W)), np.full((H, W), p2)]
        nd = -9999.0
    pots = [make_tif(f"pot_{k}.tif", b, nodata=nd, dtype=dtype) for k, b in enumerate(bands, 1)]
    return start, pots, m


def _counts(a, n):
    return np.bincount(a.ravel(), minlength=n + 1)[1:n + 1].tolist()


# CARSParams

def test_neighbourhood_setter():
    assert _params(neighborhood=4).neighborhood == 5
    assert _params(neighborhood=0).neighborhood == 3
    assert _params(neighborhood=-2).neighborhood == 3
    assert _params(neighborhood=7).neighborhood == 7
    with pytest.raises(ValueError, match="neighborhood"):
        _params(neighborhood=1)


@pytest.mark.parametrize("kw", [dict(peak_test="ring"),
                                dict(max_iterations=0), dict(threads=0)])
def test_params_validation(kw):
    with pytest.raises(ValueError):
        _params(**kw)


# run_cars

def test_meets_simple_demand(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    demand = [[400 - 60, 60]]
    res = run_cars(start, pots, tmp_path / "out", _params(demand=demand))
    st, = res.stages
    assert st.stop_reason == "deviation_zero"
    assert st.label == 1 and st.path == tmp_path / "out" / "simulated_1.tif"
    assert st.counts == demand[0] and st.demand == demand[0]
    out = read_raster(st.path)
    assert out.dtype == "uint8" and out.nodata == 255 and out.grid == read_raster(start).grid
    assert _counts(out.data, 2) == demand[0]
    assert (out.data[m == 2] == 2).all()
    assert st.tally[0, 1] == 44 and st.tally[1, 0] == 0
    assert st.iterations >= 1


def test_seed_reproducible_and_changes(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif, p2=0.97)
    p = _params(demand=[[300, 100]])
    maps = []
    for i, seed in enumerate((1, 1, 2)):
        p.seed = seed
        res = run_cars(start, pots, tmp_path / f"o{i}", p)
        maps.append(read_raster(res.stages[0].path).data)
    assert np.array_equal(maps[0], maps[1])
    assert not np.array_equal(maps[0], maps[2])


def test_threads_identical(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif, p2=0.97)
    outs = []
    for t in (1, 4):
        res = run_cars(start, pots, tmp_path / f"t{t}",
                       _params(demand=[[300, 100]], threads=t))
        outs.append(read_raster(res.stages[0].path).data)
    assert np.array_equal(outs[0], outs[1])


def test_absent_class(make_tif, tmp_path):
    m = np.ones((H, W), np.uint8)
    m[:, 15:] = 3
    start = make_tif("start.tif", m, nodata=255)
    pots = [make_tif(f"p{k}.tif", np.full((H, W), 0.99), nodata=-9999.0) for k in (1, 2, 3)]
    res = run_cars(start, pots, tmp_path / "s",
                   _params(3, demand=[[280, 20, 100]], max_iterations=50))
    st = res.stages[0]
    assert st.stop_reason in ("deviation_unchanged", "five_rises")
    assert st.counts[1] == 0


def test_unreachable_demand(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    res = run_cars(start, pots, tmp_path / "s",
                   _params(demand=[[300, 100]], transition_matrix=[[0, 0], [0, 0]]))
    st = res.stages[0]
    assert st.stop_reason == "deviation_unchanged" and st.iterations == 1
    assert np.array_equal(read_raster(st.path).data, m)


def test_max_iterations_cap(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif, block=2)
    with pytest.warns(RuntimeWarning, match="max_iterations"):
        res = run_cars(start, pots, tmp_path / "s",
                       _params(demand=[[100, 300]], max_iterations=2))
    st = res.stages[0]
    assert st.stop_reason == "max_iterations" and st.iterations == 2


def test_edge_rule(make_tif, tmp_path):
    rng = np.random.default_rng(4)
    m = np.where(rng.random((H, W)) < 0.5, 1, 2).astype(np.uint8)
    start = make_tif("start.tif", m, nodata=255)
    b1 = np.full((H, W), 128, np.uint8)
    b2 = np.full((H, W), 255, np.uint8)
    b1[-1, :] = b1[:, -1] = 0                      # LEAS bytes: last row and column are 0
    b2[-1, :] = b2[:, -1] = 0
    pots = [make_tif(f"p{k}.tif", b, nodata=0) for k, b in ((1, b1), (2, b2))]
    res = run_cars(start, pots, tmp_path / "s", _params(demand=[[50, 350]]))
    out = read_raster(res.stages[0].path).data
    assert np.array_equal(out[-1], m[-1]) and np.array_equal(out[:, -1], m[:, -1])
    assert (out != m).any()


def _three_class(make_tif):
    """Bands of class 1, 2, 3 from the top; class 2 is short but can only grow slowly."""
    m = np.ones((H, W), np.uint8)
    m[10:15] = 2
    m[15:] = 3
    start = make_tif("start.tif", m, nodata=255)
    pots = [make_tif(f"p{k}.tif", np.full((H, W), v), nodata=-9999.0)
            for k, v in ((1, 0.2), (2, 0.6), (3, 0.99))]
    return start, pots, [[180, 110, 110]]


def _direction_runs(make_tif, tmp_path, **kw):
    start, pots, demand = _three_class(make_tif)
    return [run_cars(start, pots, tmp_path / f"a{seed}",
                     _params(3, demand=demand, max_iterations=200, patch_decay=0.5, seed=seed,
                             **kw)).stages[0] for seed in range(10)]


def test_direction_rule_always(make_tif, tmp_path):
    for st in _direction_runs(make_tif, tmp_path, iterations_of_freedom=2**31 - 1):
        assert st.tally[1, 0] == 0 and st.tally[1, 2] == 0
        assert st.tally[2, 0] == 0 and st.tally[2, 1] == 0
        assert st.counts[1] >= 100


def test_direction_rule_first_iteration_only(make_tif, tmp_path):
    # reference: after the first iteration a short class can lose cells to another short class
    assert any(st.tally[1, 2] > 0 for st in _direction_runs(make_tif, tmp_path))


def test_stage_names_and_tally(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif)
    demand = [[350, 50], [330, 70]]
    res = run_cars(start, pots, tmp_path / "o", _params(demand=demand, threads=3))
    assert [s.path for s in res.stages] == [tmp_path / "o" / "simulated_1.tif",
                                            tmp_path / "o" / "simulated_2.tif"]
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["simulated_1.tif", "simulated_2.tif"]
    assert [s.label for s in res.stages] == [1, 2]
    assert res.stages[1].counts == demand[1]
    t0 = res.stages[0].tally
    assert t0.shape == (2, 2)
    assert t0[0, 0] == 384 - t0[0, 1] and t0[1, 1] == 16 - t0[1, 0]


def test_cars_progress_logger(make_tif, tmp_path, caplog):
    import logging
    start, pots, _ = _two_class(make_tif)
    logger = logging.getLogger("landuse_projector.progress")
    assert logger.propagate is False
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="landuse_projector.progress"):
            res = run_cars(start, pots, tmp_path / "o", _params(demand=[[350, 50]]))
    finally:
        logger.removeHandler(caplog.handler)
    assert [r.getMessage() for r in caplog.records if r.name == logger.name] == res.log


def test_later_stage_can_stop_without_iterations(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif)
    res = run_cars(start, pots, tmp_path / "s", _params(demand=[[350, 50], [350, 50]]))
    a, b = res.stages
    assert a.stop_reason == "deviation_zero" and b.iterations == 0
    assert b.stop_reason == "deviation_zero"
    assert np.array_equal(read_raster(a.path).data, read_raster(b.path).data)


def test_on_iteration_and_log(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif)
    seen = []
    lines = []

    def cb(s):
        assert not s.map.flags.writeable
        seen.append((s.stage, s.iteration, list(s.counts), s.deviation))

    res = run_cars(start, pots, tmp_path / "s", _params(demand=[[350, 50]]), log=lines.append,
                   on_iteration=cb)
    st = res.stages[0]
    assert [s[1] for s in seen] == list(range(1, st.iterations + 1))
    assert seen[-1][2] == st.counts and seen[-1][3] == 0
    assert res.log == lines
    assert lines[0] == "Year: 0"
    assert lines[1].startswith("Deviation: 68 , dDeviation:-68 , Threhold:")
    it = [ln for ln in lines if ln.startswith("Count Pixel:")]
    assert len(it) == st.iterations
    assert it[0].startswith("Count Pixel: 1 - ") and "  / Inertia: " in it[0]


def test_outside_class_range_written_as_nodata(make_tif, tmp_path):
    m = np.ones((H, W), np.uint8)
    m[8:12, 8:12] = 2
    m[0, :5] = 0
    start = make_tif("start.tif", m, nodata=0)
    pots = [make_tif(f"p{k}.tif", np.full((H, W), v), nodata=-9999.0) for k, v in ((1, 0.0), (2, 1.0))]
    res = run_cars(start, pots, tmp_path / "s", _params(demand=[[300, 95]]))
    out = read_raster(res.stages[0].path)
    assert out.nodata == 0 and (out.data[0, :5] == 0).all()
    assert res.stages[0].stop_reason == "deviation_zero"


def test_lulc_nodata_unset_becomes_255(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif)
    m = read_raster(start).data
    start2 = make_tif("start2.tif", m, nodata=None)
    res = run_cars(start2, pots, tmp_path / "s", _params(demand=[[350, 50]]))
    assert read_raster(res.stages[0].path).nodata == 255


def test_uint8_potentials_read_on_254_grid(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif, dtype="uint8")
    res = run_cars(start, pots, tmp_path / "s", _params(demand=[[350, 50]]))
    assert res.stages[0].stop_reason == "deviation_zero"


def test_validation(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    out = tmp_path / "s"
    with pytest.raises(ValueError):
        run_cars(start, pots[:1], out, _params(demand=[[350, 50]]))
    with pytest.raises(ValueError):
        run_cars(start, pots, out, _params(demand=[]))
    with pytest.raises(ValueError):
        run_cars(start, pots, out, _params(demand=[[1, 2, 3]]))
    with pytest.raises(ValueError):
        run_cars(start, pots, out, _params(demand=[[350, 50]], neighborhood_weights=[1.0]))
    with pytest.raises(ValueError):
        run_cars(start, pots, out, _params(demand=[[350, 50]], transition_matrix=[[1, 1]]))
    f32 = [make_tif(f"f{k}.tif", np.zeros((H, W)), nodata=-9999.0, dtype="float32") for k in (1, 2)]
    with pytest.raises(ValueError):
        run_cars(start, f32, out, _params(demand=[[350, 50]]))
    u8 = make_tif("u8.tif", np.ones((H, W), np.uint8), nodata=0)
    with pytest.raises(ValueError):
        run_cars(start, [u8, pots[1]], out, _params(demand=[[350, 50]]))
    zero = make_tif("z.tif", np.where(m == 2, 0, 1).astype(np.uint8), nodata=255)
    with pytest.raises(ValueError):
        run_cars(zero, pots, out, _params(demand=[[350, 50]]))
    f_map = make_tif("fm.tif", m.astype(np.float32), nodata=255)
    with pytest.raises(ValueError):
        run_cars(f_map, pots, out, _params(demand=[[350, 50]]))
    bad_c = make_tif("c.tif", np.ones((H, W), np.int16), nodata=255)
    with pytest.raises(ValueError):
        run_cars(start, pots, out, _params(demand=[[350, 50]]), constraint_path=bad_c)
    other = make_tif("o.tif", np.ones((H + 1, W)), nodata=-9999.0)
    with pytest.raises(ValueError):
        run_cars(start, [pots[0], other], out, _params(demand=[[350, 50]]))


def test_constraint_freezes_cells(make_tif, tmp_path):
    start, pots, m = _two_class(make_tif)
    pol = np.ones((H, W), np.uint8)
    pol[:, :8] = 0
    pol[0, :] = 255
    c = make_tif("pol.tif", pol, nodata=255)
    res = run_cars(start, pots, tmp_path / "s", _params(demand=[[300, 100]]), constraint_path=c)
    out = read_raster(res.stages[0].path).data
    assert np.array_equal(out[:, :8], m[:, :8]) and np.array_equal(out[0], m[0])
    assert (out != m).any()


def test_gather_pairs():
    P4 = np.arange(2 * 2 * 2 * 3, dtype=np.float64).reshape(2, 2, 2, 3)
    cur = np.array([[1, 2, 0], [2, 1, 255]], np.uint8)
    out = np.empty((2, 2, 3))
    gather_pairs(P4, cur, 1, 2, out)
    for r in range(2):
        for c in range(3):
            row = cur[r, c] - 1 if 1 <= cur[r, c] <= 2 else 0
            assert out[:, r, c].tolist() == P4[row, :, r, c].tolist()


def test_pair_stack(make_tif, tmp_path):
    start, _, m = _two_class(make_tif)
    pair = [[make_tif(f"q{i}{j}.tif", np.full((H, W), 1.0 if j == 1 else 0.0), nodata=-9999.0)
             for j in (0, 1)] for i in (0, 1)]
    res = run_cars(start, pair, tmp_path / "s", _params(demand=[[350, 50]]))
    assert res.stages[0].stop_reason == "deviation_zero"
    assert [p.name for p in (tmp_path / "s").iterdir()] == ["simulated_1.tif"]
    with pytest.raises(ValueError):
        run_cars(start, [pair[0]], tmp_path / "t", _params(demand=[[350, 50]]))


@pytest.mark.parametrize("shape", ["int_item", "int_first", "none_item", "bare_path", "bare_str", "mixed",
                                   "short_row", "row_of_ints", "generator"])
def test_malformed_potential_shapes_raise_value_error(make_tif, tmp_path, shape):
    start, pots, _ = _two_class(make_tif)
    bad = {"int_item": [pots[0], 7], "int_first": [7, pots[0]], "none_item": [pots[0], None], "bare_path": pots[0],
           "bare_str": "ab", "mixed": [pots[0], [pots[0], pots[1]]],
           "short_row": [[pots[0], pots[1]], [pots[0]]], "row_of_ints": [[1, 2], [3, 4]],
           "generator": (q for q in pots)}[shape]
    with pytest.raises(ValueError, match="potential paths"):
        run_cars(start, bad, tmp_path / "s", _params(demand=[[350, 50]]))


def test_module_has_no_warnings_for_normal_run(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_cars(start, pots, tmp_path / "s", _params(demand=[[350, 50]]))


# Bhopal oracle (B-CARS-REP-01 to -10)

_REPS = [r for r in (f"B-CARS-REP-{i:02d}" for i in range(1, 11))
         if (RUNS / r / "outputs" / "simBhopal2020Simulation_1.tif").is_file()]
_LEAS = RUNS / "B-LEAS-BASE" / "outputs"
_have = BHOPAL.is_dir() and _LEAS.is_dir() and len(_REPS) >= 2
ORACLE_SEEDS = range(40)
MIN_GATED = 10          # spec 10: groups with fewer runs on either side are descriptive only
_N = 5


def _metrics(sim, start, truth, nodata, cell_area):
    from landuse_projector.evaluate.fom import fom_arrays
    from landuse_projector.evaluate.kappa import kappa_arrays
    from landuse_projector.evaluate.landscape import landscape_metrics
    from landuse_projector.evaluate.transitions import transition_counts
    out = {"FoM": fom_arrays(start, truth, sim, nodata, _N).fom,
           "Kappa": kappa_arrays(sim, truth, nodata, _N).kappa}
    tc = transition_counts(start, sim, _N)
    for i in range(_N):
        for j in range(_N):
            out[f"T{i + 1}{j + 1}"] = int(tc[i, j])
    for k, d in landscape_metrics(sim, range(1, _N + 1), cell_area).items():
        for name, v in d.items():
            out[f"{name}_{k}"] = float(v)
    return out


@pytest.fixture(scope="module")
def bhopal_oracle(tmp_path_factory):
    """Metrics per run and whether each run met demand, for the port seeds and the reference repeats."""
    start = read_raster(BHOPAL / "lulc_2010.tif")
    truth = read_raster(BHOPAL / "lulc_2020_observed.tif").data
    area = abs(start.grid.transform.a * start.grid.transform.e)
    pots = [_LEAS / f"DevPotential_band_{k}.tif" for k in range(1, 6)]
    ref_p, _ = read_cars_tmp(RUNS / "B-CARS-REP-01" / "Parameterfile" / "CARSparameters.tmp")
    demand = list(ref_p.demand[0])
    port, runs = [], []
    for seed in ORACLE_SEEDS:
        d = tmp_path_factory.mktemp(f"bhopal_cars_{seed}")
        p = CARSParams(**{**ref_p.__dict__, "seed": seed})
        res = run_cars(BHOPAL / "lulc_2010.tif", pots, d, p,
                       constraint_path=BHOPAL / "restriction.tif")
        runs.append(res)
        sim = read_raster(res.stages[0].path).data
        port.append((_metrics(sim, start.data, truth, start.nodata, area), res.stages[0].counts == demand))
    ref = []
    for r in _REPS:
        sim = read_raster(RUNS / r / "outputs" / "simBhopal2020Simulation_1.tif").data
        counts = [int((sim == k).sum()) for k in range(1, _N + 1)]
        ref.append((_metrics(sim, start.data, truth, start.nodata, area), counts == demand))
    return port, ref, runs


def _rule(port, ref):
    """Spec 10 rule per metric: rows of (name, port mean, reference mean, reference sd, gap, p, ok)."""
    from scipy.stats import mannwhitneyu
    rows = []
    for key in ref[0]:
        a = np.array([m[key] for m in port], float)
        b = np.array([m[key] for m in ref], float)
        sd = b.std(ddof=1)
        gap = abs(a.mean() - b.mean())
        same = a.std() == 0 and b.std() == 0 and gap == 0
        p = 1.0 if same else float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
        rows.append((key, a.mean(), b.mean(), sd, gap, p, gap <= 2 * sd and p >= 0.05))
    return rows


@pytest.mark.bhopal
@pytest.mark.skipif(not _have, reason="reference runs not present")
def test_cars_vs_ref(bhopal_oracle):
    """Spec 10 oracle, split by the maintainer's ruling: metrics are compared on the runs that met
    demand (gap <= 2 reference sd and Mann-Whitney p >= 0.05 per metric), and the share of runs that
    stopped short of demand is compared on its own (Fisher exact p >= 0.05)."""
    from scipy.stats import fisher_exact
    port_all, ref_all, runs = bhopal_oracle
    port = [m for m, met in port_all if met]
    ref = [m for m, met in ref_all if met]
    short = [len(port_all) - len(port), len(ref_all) - len(ref)]
    p_short = float(fisher_exact([[short[0], len(port)], [short[1], len(ref)]])[1])
    print(f"stopped short of demand: port {short[0]} of {len(port_all)}, ref {short[1]} of "
          f"{len(ref_all)}, Fisher p {p_short:.3g}")
    reasons = [r.stages[0].stop_reason for r in runs]
    print("stop reasons:", {k: reasons.count(k) for k in set(reasons)})
    rows = _rule(port, ref)
    for key, pm, qm, sd, gap, p, ok in rows:
        print(f"{key}: port {pm:.6g} ref {qm:.6g} sd {sd:.4g} gap {gap:.4g} p {p:.3g} "
              f"{'pass' if ok else 'FAIL'}")
    misses = [r[0] for r in rows if not r[6]]
    if min(len(port_all), len(ref_all)) < MIN_GATED:
        if misses:
            warnings.warn(f"descriptive only ({len(ref_all)} reference runs): {misses}", stacklevel=1)
        return
    assert p_short >= 0.05, short
    assert min(len(port), len(ref)) >= 2, "too few runs met demand to compare"
    assert not misses, misses


@pytest.mark.bhopal
@pytest.mark.skipif(not _have, reason="reference runs not present")
def test_cars_formats_vs_ref(bhopal_oracle):
    _, _, runs = bhopal_oracle
    res = runs[0]
    ppf = RUNS / "B-CARS-REP-01" / "Parameterfile"
    assert res.stages[0].tally.shape == (5, 5)
    out = read_raster(res.stages[0].path)
    ref = read_raster(RUNS / "B-CARS-REP-01" / "outputs" / "simBhopal2020Simulation_1.tif")
    assert (out.dtype, out.nodata, out.data.shape) == (ref.dtype, ref.nodata, ref.data.shape)
    assert res.stages[0].counts == list(read_cars_tmp(ppf / "CARSparameters.tmp")[0].demand[0])


def test_module_names():
    assert callable(cars.run_cars)


def test_uint8_nodata_low_byte_matches_sampling(make_tif, tmp_path, monkeypatch):
    start, pots, m = _two_class(make_tif)
    m2 = m.copy()
    m2[0, :3] = 255
    s = make_tif("neg.tif", m2, nodata=255)
    real = cars.read_raster

    def neg(path, *a, **k):                  # a TIFF cannot store -1 in uint8
        r = real(path, *a, **k)
        if path == s:
            r.nodata = -1.0
        return r
    monkeypatch.setattr(cars, "read_raster", neg)
    res = run_cars(s, pots, tmp_path / "s", _params(demand=[[350, 47]]))
    assert res.stages[0].stop_reason == "deviation_zero"
    out = read_raster(res.stages[0].path)
    assert out.nodata == 255 and (out.data[0, :3] == 255).all()


def test_dev_type_out_of_range_raises(make_tif, tmp_path):
    start, pots, _ = _two_class(make_tif)
    for bad in (3, -1):
        with pytest.raises(ValueError, match="dev_type"):
            run_cars(start, pots, tmp_path / "s", _params(demand=[[350, 50]], dev_type=bad))


def test_edge_cells_change_with_valid_edge_potentials(make_tif, tmp_path):
    rng = np.random.default_rng(4)
    m = np.where(rng.random((H, W)) < 0.5, 1, 2).astype(np.uint8)
    start = make_tif("start.tif", m, nodata=255)
    pots = [make_tif(f"p{k}.tif", np.full((H, W), v), nodata=None) for k, v in ((1, 0.0), (2, 1.0))]
    res = run_cars(start, pots, tmp_path / "s", _params(demand=[[50, 350]]))
    out = read_raster(res.stages[0].path).data
    assert (out[-1] != m[-1]).any() or (out[:, -1] != m[:, -1]).any()
