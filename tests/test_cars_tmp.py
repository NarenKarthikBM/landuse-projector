from pathlib import Path

import pytest
import yaml
from carsfmt import write_cars_tmp

from landuse_projector.allocate.cars import CARSParams
from landuse_projector.io.cars_tmp import read_cars_tmp

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "reference" / "runs"


def _params(**kw):
    base = dict(neighborhood=5, patch_decay=0.7, expansion_coef=0.02, seed_fraction=0.001, threads=4,
                neighborhood_weights=[1.0, 0.5, 0.25], transition_matrix=[[1, 1, 0], [0, 1, 1], [1, 1, 1]],
                demand=[[10, 20, 30], [11, 19, 30]], dev_type=2, dev_weight=0.4)
    base.update(kw)
    return CARSParams(**base)


def _write(tmp_path, params=None, **kw):
    args = dict(start_path="/d/start.tif", potential_paths=[f"/d/p{k}.tif" for k in (1, 2, 3)],
                out_path="/o/sim.tif", constraint_path="/d/r.tif", params=params or _params())
    args.update(kw)
    return write_cars_tmp(tmp_path / "CARSparameters.tmp", **args)


def _lines(tmp_path):
    return (tmp_path / "CARSparameters.tmp").read_bytes().decode().split("\r\n")


def test_tmp_roundtrip(tmp_path):
    p = _params()
    q, info = read_cars_tmp(_write(tmp_path, p))
    assert q == p
    assert info["start_path"] == Path("/d/start.tif")
    assert info["out_path"] == Path("/o/sim.tif")
    assert info["constraint_path"] == Path("/d/r.tif")
    assert [x.name for x in info["potential_paths"]] == ["p1.tif", "p2.tif", "p3.tif"]
    assert info["threads"] == 4 and info["year_labels"] == [1, 2]
    assert info["encoding"] == "utf-8" and info["warnings"] == []


def test_crlf(tmp_path):
    raw = _write(tmp_path).read_bytes()
    assert raw.endswith(b"\r\n") and raw.count(b"\n") == raw.count(b"\r\n")


def test_layout_and_number_format(tmp_path):
    _write(tmp_path, _params(patch_decay=1.0, expansion_coef=1e-05), threads=2)
    L = _lines(tmp_path)
    assert L[:3] == ["<Input classes>", "3", "<Input LULC>"]
    assert L[L.index("<Patch generation>") + 1] == "1"
    assert L[L.index("<Expansion coefficient>") + 1] == "1e-05"
    assert L[L.index("<Input thread count>") + 1] == "2"
    assert L[L.index("<Neighborhood Weight>") + 1] == "1,0.5,0.25"
    i = L.index("<Years and corresponding demands>")
    assert L[i + 1:i + 3] == ["1,10,20,30", "2,11,19,30"]
    assert L[L.index("<Development type exist>") + 1] == "1"
    assert L[L.index("<Development type>") + 1] == "2"
    assert L[-2] == "0.4" and L[-1] == ""


def test_zone_off_and_no_constraint(tmp_path):
    _write(tmp_path, _params(dev_type=0, dev_weight=0.5), constraint_path=None)
    L = _lines(tmp_path)
    assert L[L.index("<Development type exist>") + 1] == "0"
    assert L[L.index("<Development type>") + 1] == ""
    assert L[L.index("<Input Policy>") + 1] == ""
    p, info = read_cars_tmp(tmp_path / "CARSparameters.tmp")
    assert info["constraint_path"] is None and p.dev_type == 0 and p.dev_weight == 0.5


def _edit(tmp_path, fn, encoding="utf-8", sep="\r\n"):
    src = _write(tmp_path)
    L = src.read_bytes().decode().split("\r\n")[:-1]
    out = tmp_path / "e.tmp"
    out.write_bytes(sep.join(fn(L)).encode(encoding))
    return out


def test_reader_lf_and_any_order(tmp_path):
    def fn(L):
        i = L.index("<Percentage of seeds>")
        return L[i:i + 2] + L[:i] + L[i + 2:]
    p, info = read_cars_tmp(_edit(tmp_path, fn, sep="\n"))
    assert p.seed_fraction == 0.001 and info["warnings"] == []


def test_reader_missing_tag(tmp_path):
    def fn(L):
        i = L.index("<Expansion coefficient>")
        return L[:i] + L[i + 2:]
    with pytest.raises(ValueError, match="Expansion coefficient"):
        read_cars_tmp(_edit(tmp_path, fn))


@pytest.mark.parametrize("tag,drop", [("<Input Probability Folder>", 1), ("<Neighborhood Weight>", 0),
                                      ("<Transition matrix>", 1), ("<Years and corresponding demands>", 1)])
def test_reader_count_mismatch(tmp_path, tag, drop):
    def fn(L):
        i = L.index(tag) + 1
        if drop:
            return L[:i] + L[i + 1:]
        L[i] = "1,0.5"
        return L
    with pytest.raises(ValueError, match=tag.strip("<>")):
        read_cars_tmp(_edit(tmp_path, fn))


def test_reader_short_matrix_row_and_demand_fields(tmp_path):
    def fn(L):
        L[L.index("<Transition matrix>") + 1] = "1,1"
        return L
    with pytest.raises(ValueError, match="Transition matrix"):
        read_cars_tmp(_edit(tmp_path, fn))

    def fn2(L):
        L[L.index("<Years and corresponding demands>") + 1] = "1,10,20"
        return L
    with pytest.raises(ValueError, match="demands"):
        read_cars_tmp(_edit(tmp_path, fn2))


def test_reader_atof_atoi_rules(tmp_path):
    def fn(L):
        L[L.index("<Patch generation>") + 1] = "0.1abc"
        L[L.index("<Expansion coefficient>") + 1] = "xyz"
        L[L.index("<Input Neighborhood>") + 1] = "7x"
        L[L.index("<Development type>") + 1] = "2.9"
        L[L.index("<Years and corresponding demands>") + 1] = "1,10.9,20,30.5"
        L[L.index("<Neighborhood Weight>") + 1] = "1,,0.5,0.25,"
        return L
    p, _ = read_cars_tmp(_edit(tmp_path, fn))
    assert p.patch_decay == 0.1 and p.expansion_coef == 0.0 and p.neighborhood == 7
    assert p.dev_type == 2 and p.demand[0] == [10, 20, 30]
    assert p.neighborhood_weights == [1.0, 0.5, 0.25]


def test_reader_warnings(tmp_path):
    def fn(L):
        return (L + ["<Iteration of freedom>", "5", "<Input patch size>", "3", "<Mystery>", "1",
                     "<Input Neighborhood>", "9"])
    p, info = read_cars_tmp(_edit(tmp_path, fn))
    assert p.neighborhood == 9 and p.iterations_of_freedom == 1
    text = " ".join(info["warnings"])
    for name in ("Iteration of freedom", "Input patch size", "Mystery", "Input Neighborhood"):
        assert name in text


def test_reader_encodings(tmp_path):
    def fn(L):
        L[L.index("<Input LULC>") + 1] = "D:/数据/start.tif"
        return L
    _, info = read_cars_tmp(_edit(tmp_path, fn, encoding="gbk"))
    assert info["encoding"] == "gbk" and info["start_path"] == Path("D:/数据/start.tif")

    def fn2(L):
        L[L.index("<Input LULC>") + 1] = "D:/caf\u00e9/start.tif"
        return L
    _, info = read_cars_tmp(_edit(tmp_path, fn2, encoding="latin-1"))
    assert info["encoding"] == "latin-1" and info["start_path"] == Path("D:/caf\u00e9/start.tif")


def test_reader_trailing_blank_lines_ignored(tmp_path):
    out = _edit(tmp_path, lambda L: L + ["", ""])
    p, _ = read_cars_tmp(out)
    assert p == _params()


_TMPS = sorted(RUNS.glob("*/Parameterfile/CARSparameters.tmp")) if RUNS.is_dir() else []


@pytest.mark.bhopal
@pytest.mark.skipif(not _TMPS, reason="reference runs not present")
@pytest.mark.parametrize("tmp", _TMPS, ids=lambda t: t.parts[-3])
def test_reads_reference_tmp(tmp):
    p, info = read_cars_tmp(tmp)
    assert len(info["potential_paths"]) == 5 and p.threads == info["threads"]
    manifest = yaml.safe_load((tmp.parents[1] / "manifest.yaml").read_text(encoding="utf-8"))
    m = manifest["parameters"]
    if "cars_neighborhood_size" not in m:
        return
    assert p.neighborhood == m["cars_neighborhood_size"]
    assert p.patch_decay == pytest.approx(m["cars_patch_generation_threshold"])
    assert p.expansion_coef == pytest.approx(m["cars_expansion_coefficient"])
    assert p.seed_fraction == pytest.approx(m["cars_percentage_of_seeds"])
    assert p.threads == m["cars_threads"]
    assert p.demand[0] == list(m["cars_demand"].values())
    assert p.transition_matrix == [list(r) for r in m["cars_transition_matrix"].values()]
    assert p.neighborhood_weights == pytest.approx(list(m["cars_neighborhood_weights"].values()))
    assert (p.dev_type > 0) == bool(m.get("cars_development_zone", False))
