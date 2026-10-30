import numpy as np
import pytest

from landuse_projector import Experiment

pytest.importorskip("matplotlib")
from landuse_projector.viz import make_gif, save_snapshot  # noqa: E402


def test_snapshot_and_gif(tmp_path):
    a = np.array([[1, 2], [3, 0]], np.uint8)
    p = save_snapshot(a, {1: "A", 2: "B", 3: "C"}, tmp_path / "s.png", title="t")
    g = make_gif([p, p], tmp_path / "s.gif")
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and g.read_bytes()[:3] == b"GIF"


def test_pipeline_snapshots(tiny_experiment):
    import yaml
    d = yaml.safe_load(tiny_experiment.read_text())
    d["snapshots"] = {"every": 2, "gif": True}
    d["runs"] = 1
    tiny_experiment.write_text(yaml.safe_dump(d))
    seen = []
    res = Experiment.from_yaml(tiny_experiment).run(on_iteration=seen.append)
    snaps = res.output / "run_001" / "snapshots"
    pngs = sorted(snaps.glob("iter_*.png"))
    n = res.runs[0].metrics["iterations"]
    assert seen and len(seen) == n
    ks = sorted(int(p.stem.split("_")[1]) for p in pngs)
    assert ks == sorted(set(range(2, int(n) + 1, 2)) | {int(n)})
    assert (snaps / "run.gif").read_bytes()[:3] == b"GIF"
