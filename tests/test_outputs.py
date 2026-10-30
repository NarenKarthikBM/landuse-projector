import numpy as np
import pytest

from landuse_projector.outputs import (
    expand_potential_args,
    expansion_name,
    format_value,
    pair_name,
    potential_bands,
    potential_name,
    simulated_name,
    slug,
    write_confusion,
    write_driver_importance,
    write_metrics,
    write_pair_fits,
    write_training,
    write_transitions,
)

NAMES = {1: "Cropland", 2: "Built-up area", 3: "Forêt", 4: "!!"}


def test_slug():
    assert [slug(NAMES[k]) for k in (1, 2, 3, 4)] == ["cropland", "built_up_area", "foret", ""]
    assert slug(None) == ""


def test_names():
    assert potential_name(1, NAMES) == "potential_1_cropland.tif"
    assert potential_name(4, NAMES) == "potential_4.tif"
    assert potential_name(2) == "potential_2.tif"
    assert potential_name(1, NAMES, baseline=True) == "potential_baseline_1_cropland.tif"
    assert pair_name(1, 2, NAMES) == "potential_1_cropland_to_2_built_up_area.tif"
    assert pair_name(1, 2) == "potential_1_to_2.tif"
    assert simulated_name(2) == "simulated_2.tif"
    assert expansion_name() == "expansion.tif" and expansion_name(3) == "expansion_p3.tif"


def test_potential_bands(tmp_path):
    for n in ["potential_2_forest.tif", "potential_1_cropland.tif", "potential_baseline_1_cropland.tif",
              "potential_1_cropland_to_2_forest.tif", "potential_1_to_2.tif", "notes.txt"]:
        (tmp_path / n).write_bytes(b"")
    assert [p.name for p in potential_bands(tmp_path)] == ["potential_1_cropland.tif", "potential_2_forest.tif"]
    assert expand_potential_args([tmp_path / "x.tif", tmp_path])[0] == tmp_path / "x.tif"


def test_potential_bands_gap_and_empty(tmp_path):
    with pytest.raises(ValueError, match="no potential"):
        potential_bands(tmp_path)
    (tmp_path / "potential_1.tif").write_bytes(b"")
    (tmp_path / "potential_3.tif").write_bytes(b"")
    with pytest.raises(ValueError, match="1 to"):
        potential_bands(tmp_path)


def test_potential_bands_repeat(tmp_path):
    (tmp_path / "potential_1.tif").write_bytes(b"")
    (tmp_path / "potential_1_a.tif").write_bytes(b"")
    with pytest.raises(ValueError, match="repeat"):
        potential_bands(tmp_path)


def test_format_value():
    assert [format_value(v) for v in (3, 3.0, 0.25, float("nan"))] == ["3", "3", "0.25", "nan"]


def test_csv_writers(tmp_path):
    names = {1: "Crop", 2: "Built"}
    p = write_driver_importance(tmp_path / "m" / "d.csv", np.array([[0.75, 0.25], [0.5, 0.5]]),
                                ["dem", "slope"], names)
    assert p.read_bytes() == b"class,name,dem,slope\n1,Crop,0.75,0.25\n2,Built,0.5,0.5\n"
    p = write_training(tmp_path / "t.csv", [10, 4], [30, 36], [0.1, 0.2], [0.15, 0.25], names)
    assert p.read_text().splitlines()[0] == "class,name,positives,negatives,rmse,oob_rmse"
    assert p.read_text().splitlines()[1] == "1,Crop,10,30,0.1,0.15"
    p = write_transitions(tmp_path / "tr.csv", [np.array([[5, 1], [0, 4]])], names)
    assert p.read_text().splitlines() == ["stage,from_class,from_name,to_class,to_name,cells",
        "1,1,Crop,1,Crop,5", "1,1,Crop,2,Built,1", "1,2,Built,1,Crop,0", "1,2,Built,2,Built,4"]
    p = write_confusion(tmp_path / "c.csv", np.array([[7, 1], [2, 9]]), names)
    assert p.read_text().splitlines() == ["observed_class,observed_name,1,2", "1,Crop,7,1", "2,Built,2,9"]
    p = write_pair_fits(tmp_path / "pf.csv", [dict(from_class=1, to_class=2, allowed=1, positives=20,
                        negatives=80, used=20, fitted=1, rmse=0.3)])
    assert p.read_text().splitlines() == ["from_class,to_class,allowed,positives,negatives,used,fitted,rmse",
                                          "1,2,1,20,80,20,1,0.3"]


def test_pair_fits_blank_rmse(tmp_path):
    p = write_pair_fits(tmp_path / "pf.csv", [dict(from_class=1, to_class=2, allowed=0, positives=0,
                        negatives=0, used=0, fitted=0, rmse=None)])
    assert p.read_text().splitlines()[1] == "1,2,0,0,0,0,0,"


def test_metrics_merge(tmp_path):
    p = write_metrics(tmp_path / "metrics.csv", {"kappa": 0.5, "oa": 0.75})
    write_metrics(p, {"fom": 0.125, "kappa": 0.625}, merge=True)
    assert p.read_text().splitlines() == ["metric,value", "kappa,0.625", "oa,0.75", "fom,0.125"]
    write_metrics(p, {"fom": 0.1})
    assert p.read_text().splitlines() == ["metric,value", "fom,0.1"]
    q = write_metrics(tmp_path / "new.csv", {"a": 1.0}, merge=True)
    assert q.read_text().splitlines() == ["metric,value", "a,1"]


def test_potential_bands_last_class_with_to_digit_in_name(tmp_path):
    names = ["potential_1_cropland.tif", "potential_2_forest.tif", "potential_3_built_up_to_2020.tif"]
    for n in names:
        (tmp_path / n).write_bytes(b"")
    (tmp_path / "potential_1_cropland_to_2_forest.tif").write_bytes(b"")
    assert [p.name for p in potential_bands(tmp_path)] == names
