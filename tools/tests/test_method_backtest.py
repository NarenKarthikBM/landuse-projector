import csv
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from conftest import _tif_writer, build_tiny_experiment  # noqa: E402

from tools.method_backtest import main  # noqa: E402


def test_backtest_runs_every_method_on_every_window(tmp_path):
    exp = build_tiny_experiment(tmp_path, _tif_writer(tmp_path))
    d = tmp_path / "data"
    for i, name in enumerate(("lulc_t0", "lulc_t1", "lulc_obs")):
        (d / f"{name}.tif").rename(d / f"y_{2000 + 5 * i}.tif")
    cfg = yaml.safe_load(exp.read_text())
    cfg["calibration"] = {"t0": "data/y_2000.tif", "t1": "data/y_2005.tif"}
    cfg["allocation"]["start"] = "data/y_2005.tif"
    cfg["demand"] = {"method": "from_map", "map": "data/y_2010.tif"}
    cfg["validate"] = {"observed": "data/y_2010.tif"}
    exp.write_text(yaml.safe_dump(cfg))
    methods = tmp_path / "methods.yaml"
    a = cfg["allocation"]
    methods.write_text(yaml.safe_dump({
        "cars": {},
        "ann-inertia": {"potential": {"method": "ann", "drivers": "data/drivers"},
                        "allocation": {"method": "inertia", "neighbor_weights": a["neighbor_weights"],
                                       "transition_matrix": a["transition_matrix"]}}},
        sort_keys=False))
    out = tmp_path / "bt"
    assert main([str(exp), str(d / "y_{year}.tif"), "--methods", str(methods), "--first", "2000",
                 "--last", "2001", "--runs", "2", "--stages", "none", "--out", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "backtest.csv")))
    assert [(r["window"], r["method"]) for r in rows] == [("2000-2005-2010", "cars"),
                                                          ("2000-2005-2010", "ann-inertia")]
    assert all(r["runs"] == "2" for r in rows)
