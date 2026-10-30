import subprocess
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine


def _tif_writer(root: Path):
    def fn(name, array, nodata=None, dtype=None,
           transform=Affine(100, 0, 0, 0, -100, 8000), crs="EPSG:32643") -> Path:
        arr = np.asarray(array)
        dt = np.dtype(dtype) if dtype is not None else arr.dtype
        if arr.ndim == 2:
            arr = arr[np.newaxis]
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1],
            count=arr.shape[0], dtype=dt.name, crs=crs, transform=transform,
            nodata=nodata,
        ) as ds:
            ds.write(arr.astype(dt))
        return path

    return fn


@pytest.fixture
def make_tif(tmp_path):
    return _tif_writer(tmp_path)


class ListStream:
    """Deterministic UniformStream: uniform(n) pops the next n values."""

    def __init__(self, values):
        self._values = list(values)
        self._pos = 0

    def uniform(self, n: int) -> np.ndarray:
        if self._pos + n > len(self._values):
            raise RuntimeError("ListStream exhausted")
        out = np.asarray(self._values[self._pos:self._pos + n], dtype=np.float64)
        self._pos += n
        return out


TINY_EXPERIMENT_YAML = """
classes: {1: Cropland, 2: Forest, 3: Grassland, 4: Water, 5: Built-up}
calibration: {t0: data/lulc_t0.tif, t1: data/lulc_t1.tif}
potential: {method: leas, drivers: data/drivers, n_trees: 5, sample_rate: 0.5, threads: 2}
demand: {method: from_map, map: data/lulc_obs.tif}
allocation:
  method: cars
  start: data/lulc_t1.tif
  restrict: data/restriction.tif
  neighborhood: 3
  decay: 0.5
  expansion_coef: 0.1
  seed_fraction: 0.0001
  neighbor_weights: [1.0, 0.62, 0.26, 0.06, 0.52]
  transition_matrix: [[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,0],[0,0,0,0,1]]
validate: {observed: data/lulc_obs.tif}
seed: 7
runs: 2
output: out
"""


@pytest.fixture
def tiny_experiment(tmp_path, make_tif) -> Path:
    """A 30x30, 5-class experiment (t0, t1, observed, 3 drivers, restriction); returns its YAML."""
    return build_tiny_experiment(tmp_path, make_tif)


def build_tiny_experiment(tmp_path: Path, make_tif) -> Path:
    """Write the tiny experiment under ``tmp_path`` (usable from wider-scoped fixtures)."""
    rng = np.random.default_rng(1234)
    h = w = 30
    rows, cols = np.mgrid[0:h, 0:w]
    t0 = (1 + (rows // 6 + cols // 6) % 5).astype(np.uint8)

    def change(base, share):
        out = base.copy()
        hit = rng.random(base.shape) < share
        out[hit] = 1 + (base[hit] + rng.integers(0, 4, int(hit.sum()))) % 5
        return out

    t1 = change(t0, 0.15)
    obs = change(t1, 0.10)
    make_tif("data/lulc_t0.tif", t0, nodata=255, dtype="uint8")
    make_tif("data/lulc_t1.tif", t1, nodata=255, dtype="uint8")
    make_tif("data/lulc_obs.tif", obs, nodata=255, dtype="uint8")
    for name, arr in (("dist_road.tif", np.hypot(rows - 10, cols - 20)),
                      ("elevation.tif", rows * 3.0 + rng.random((h, w))),
                      ("slope.tif", rng.random((h, w)) * 10)):
        make_tif(f"data/drivers/{name}", arr.astype(np.float32), nodata=-9999.0, dtype="float32")
    restrict = np.ones((h, w), np.uint8)
    restrict[:3, :3] = 0
    make_tif("data/restriction.tif", restrict, nodata=255, dtype="uint8")
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(TINY_EXPERIMENT_YAML, encoding="utf-8")
    return cfg


@pytest.fixture
def tiny_four_maps(tmp_path, make_tif):
    """The tiny experiment plus ``lulc_t2.tif`` (t1 + 10 % change) and the holdout ``lulc_t3.tif``.

    Returns ``(exp_yaml, [t0, t1, t2, t3])`` as paths. t2 and t3 use their own rng, so the
    tiny experiment's draws are unchanged.
    """
    cfg = build_tiny_experiment(tmp_path, make_tif)
    rng = np.random.default_rng(4321)

    def change(base, share):
        out = base.copy()
        hit = rng.random(base.shape) < share
        out[hit] = 1 + (base[hit] + rng.integers(0, 4, int(hit.sum()))) % 5
        return out

    with rasterio.open(tmp_path / "data/lulc_t1.tif") as ds:
        t1 = ds.read(1)
    t2 = change(t1, 0.10)
    t3 = change(t2, 0.10)
    make_tif("data/lulc_t2.tif", t2, nodata=255, dtype="uint8")
    make_tif("data/lulc_t3.tif", t3, nodata=255, dtype="uint8")
    maps = [tmp_path / f"data/lulc_t{i}.tif" for i in range(4)]
    return cfg, maps


ROOT = Path(__file__).resolve().parent.parent
SUFFIXES = (".md", ".py", ".yaml", ".yml", ".toml", ".cff")
SKIP = {"tests/test_provenance.py"}


def repo_text_files():
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    return [ROOT / f for f in out if f.endswith(SUFFIXES) and f not in SKIP and (ROOT / f).is_file()]
