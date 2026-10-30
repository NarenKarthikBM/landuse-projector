"""Neighbourhood share drivers."""
from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import numpy as np

from landuse_projector.io.raster import read_raster, write_raster
from landuse_projector.potential.drivers import list_drivers

__all__ = ["NBHD_NODATA", "class_shares", "nbhd_name", "prepare_neighbourhood_drivers",
           "radius_in_cells"]

NBHD_NODATA = -9999.0


def radius_in_cells(radius_m: float, cell_size: float) -> int:
    """Radius in whole cells."""
    return max(1, math.floor(radius_m / cell_size + 0.5))


def nbhd_name(radius_m: float, k: int) -> str:
    """File name nbhd_r{radius_m:g}m_c{k}.tif."""
    return f"nbhd_r{radius_m:g}m_c{k}.tif"


def _disc_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Sum of a over the disc dy^2 + dx^2 <= r^2 around each cell; outside the grid counts 0."""
    h, w = a.shape
    pad = np.zeros((h + 2 * r, w + 2 * r), np.int32)
    pad[r:r + h, r:r + w] = a
    cs = np.zeros((h + 2 * r, w + 2 * r + 1), np.int32)
    np.cumsum(pad, axis=1, out=cs[:, 1:])
    out = np.zeros((h, w), np.int32)
    for dy in range(-r, r + 1):
        hw = math.isqrt(r * r - dy * dy)
        rows = slice(r + dy, r + dy + h)
        out += cs[rows, r + hw + 1:r + hw + 1 + w] - cs[rows, r - hw:r - hw + w]
    return out


def class_shares(lulc: np.ndarray, nodata: float | None, n_classes: int,
                 radius_cells: int) -> np.ndarray:
    """Class shares within a radius, (n_classes, H, W) float32."""
    lulc = np.asarray(lulc)
    valid = (lulc >= 1) & (lulc <= n_classes)
    if nodata is not None:
        valid &= lulc != nodata
    total = _disc_sum(valid.astype(np.int32), radius_cells)
    out = np.full((n_classes,) + lulc.shape, NBHD_NODATA, np.float32)
    has = total > 0
    for k in range(1, n_classes + 1):
        n_k = _disc_sum((valid & (lulc == k)).astype(np.int32), radius_cells)
        out[k - 1][has] = (n_k[has] / total[has]).astype(np.float32)
    return out


def _write_shares(src: Path, out_dir: Path, radii_m: list[float], n_classes: int) -> None:
    r = read_raster(src)
    cell = math.sqrt(abs(r.grid.transform.a * r.grid.transform.e))
    for radius in radii_m:
        shares = class_shares(r.data, r.nodata, n_classes, radius_in_cells(radius, cell))
        for k in range(1, n_classes + 1):
            write_raster(out_dir / nbhd_name(radius, k), shares[k - 1], r.grid, "float32",
                         NBHD_NODATA)


def prepare_neighbourhood_drivers(drivers: Path, t0: Path, start: Path, radii_m: list[float],
                                  n_classes: int, folder: Path) -> tuple[Path, dict[str, Path]]:
    """Write the share drivers; returns the driver folder and the future map."""
    folder = Path(folder)
    names = [nbhd_name(r, k) for r in radii_m for k in range(1, n_classes + 1)]
    result = (folder / "drivers", {n: folder / "predict" / n for n in names})
    if folder.exists():
        return result
    base = list_drivers(drivers)
    clash = {p.name for p in base} & set(names)
    if clash:
        raise ValueError(f"driver names clash with neighbourhood drivers: {sorted(clash)}")
    tmp = folder.with_name(folder.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "drivers").mkdir(parents=True)
    for p in base:
        try:
            os.link(p, tmp / "drivers" / p.name)
        except OSError:
            shutil.copy2(p, tmp / "drivers" / p.name)
    _write_shares(Path(t0), tmp / "drivers", radii_m, n_classes)
    _write_shares(Path(start), tmp / "predict", radii_m, n_classes)
    tmp.rename(folder)
    return result
