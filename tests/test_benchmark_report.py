import csv
import json

import pytest

from landuse_projector.benchmark import BenchmarkConfig, run_benchmark
from landuse_projector.benchmark_report import write_report
from tests.conftest import _tif_writer, build_tiny_experiment

SECTIONS = ["## Setup", "## Results", "## Comparisons", "## Shapes", "## Map-error floor",
            "## How to read this"]


@pytest.fixture(scope="module")
def tiny_benchmark_result(tmp_path_factory):
    root = tmp_path_factory.mktemp("bench")
    exp = build_tiny_experiment(root, _tif_writer(root))
    cfg = BenchmarkConfig(experiment=exp, holdout=root / "data" / "lulc_obs.tif",
                          methods={"default": {}, "slow-decay": {"allocation": {"decay": 0.9}}},
                          runs=3, output=root / "bench")
    return run_benchmark(cfg)


def test_report_sections_and_files(tiny_benchmark_result):
    res = tiny_benchmark_result
    paths = write_report(res)
    assert all(p.is_file() for p in paths)
    md = (res.output / "REPORT.md").read_text(encoding="utf-8")
    pos = [md.index(s) for s in SECTIONS]
    assert pos == sorted(pos)
    assert "slow-decay vs default" in md and res.comparisons[0].verdict in md
    assert "true amounts given" in md
    # the null-resolution sentence names the same word the Results table uses for "no resolution"
    assert "'never' means it does not" in md
    assert "never" in md.split("## Results")[1].split("## Comparisons")[0] or all(
        v is not None for v in res.null_resolution.values())
    summary = json.loads((res.output / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["methods"]) == {"default", "slow-decay"}
    assert set(summary) == {"config", "notes", "null_scores", "methods", "comparisons",
                            "null_resolution", "floor", "versions"}
    assert summary["null_scores"]["fom_b"] == 0.0
    assert summary["null_scores"]["agree_r1"] == pytest.approx(res.null_scores["agree_r1"])
    # How to read this: one bullet per paragraph, and the verdict caveats
    how = md.split("## How to read this")[1]
    assert sum(line.startswith("- ") for line in how.splitlines()) == 5
    assert "does not enter the verdict" in how and "depends on" in how
    # A to D with one decimal
    row = next(line for line in md.splitlines() if line.startswith("| default |")).split(" | ")
    assert all(len(v.split(".")[1]) == 1 for v in row[5:9])
    assert summary["floor"]["per_class"]
    assert "python" in summary["versions"]
    assert b"\r" not in (res.output / "runs.csv").read_bytes()
    rows = list(csv.DictReader((res.output / "runs.csv").open(encoding="utf-8")))
    assert len(rows) == 3 + 3 + 1
    assert rows[-1]["method"] == "no-change" and rows[-1]["fom"] != ""
    assert {"method", "run", "seed", "status", "error", "fom", "agree_r3"} <= set(rows[0])


def test_report_without_floor(tiny_benchmark_result, tmp_path):
    import dataclasses
    res = dataclasses.replace(tiny_benchmark_result, floor=None, output=tmp_path / "r")
    write_report(res)
    md = (tmp_path / "r" / "REPORT.md").read_text(encoding="utf-8")
    assert "not available (needs three or more dated maps)" in md
    assert json.loads((tmp_path / "r" / "summary.json").read_text())["floor"] is None


def test_charts_written_with_viz(tiny_benchmark_result, tmp_path):
    pytest.importorskip("matplotlib")
    import dataclasses
    res = dataclasses.replace(tiny_benchmark_result, output=tmp_path / "c")
    write_report(res)
    for name in ("fom_by_method.png", "agreement_by_resolution.png"):
        assert (tmp_path / "c" / name).stat().st_size > 0


def test_no_charts_without_viz(tiny_benchmark_result, tmp_path, monkeypatch):
    import builtins
    import dataclasses
    real = builtins.__import__

    def fake(name, *a, **kw):
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake)
    res = dataclasses.replace(tiny_benchmark_result, output=tmp_path / "n")
    write_report(res)
    assert "viz extra" in (tmp_path / "n" / "REPORT.md").read_text(encoding="utf-8")
    assert not (tmp_path / "n" / "fom_by_method.png").exists()


def test_report_paths_normalised(tiny_benchmark_result, tmp_path):
    import dataclasses
    res = tiny_benchmark_result
    ho = res.config.holdout
    cfg = res.config.model_copy(update={"holdout": ho.parent / ".." / ho.parent.name / ho.name})
    write_report(dataclasses.replace(res, config=cfg, output=tmp_path / "p"))
    setup = (tmp_path / "p" / "REPORT.md").read_text(encoding="utf-8").split("## Results")[0]
    assert f"- Holdout map: {ho}" in setup and "/../" not in setup


def test_results_table_has_potential_seconds(tiny_benchmark_result):
    write_report(tiny_benchmark_result)
    md = (tiny_benchmark_result.output / "REPORT.md").read_text(encoding="utf-8")
    header = next(line for line in md.splitlines() if line.startswith("| Method |"))
    assert header.rstrip(" |").endswith("potential s")
