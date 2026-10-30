"""Raster I/O: GTiff with no creation options by default."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    transform: Affine
    crs: CRS | None

    def same_as(self, other: Grid) -> bool:
        return (
            self.width == other.width
            and self.height == other.height
            and self.transform.almost_equals(other.transform)
            and self.crs == other.crs
        )


@dataclass
class Raster:
    data: np.ndarray
    grid: Grid
    nodata: float | None
    dtype: str


def read_raster(path: str | Path, all_bands: bool = False) -> Raster:
    with rasterio.open(path) as ds:
        data = ds.read() if all_bands else ds.read(1)
        grid = Grid(ds.width, ds.height, ds.transform, ds.crs)
        return Raster(data, grid, ds.nodata, ds.dtypes[0])


def write_raster(
    path: str | Path,
    data: np.ndarray,
    grid: Grid,
    dtype: str,
    nodata: float | None,
    compress: str | None = None,
) -> Path:
    # nodata is passed once; GTiff stores it file-wide (one GDAL_NODATA tag).
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[np.newaxis]
    elif arr.ndim != 3:
        raise ValueError("data must be 2-D or 3-D")
    opts = {}
    if compress is not None:
        opts["compress"] = compress
    with rasterio.open(
        path, "w", driver="GTiff", width=grid.width, height=grid.height,
        count=arr.shape[0], dtype=dtype, crs=grid.crs,
        transform=grid.transform, nodata=nodata, **opts,
    ) as ds:
        ds.write(arr.astype(dtype, copy=False))
    return path


def is_nodata(values: np.ndarray, nodata: float | None) -> np.ndarray:
    """Mask of cells equal to ``nodata``; a NaN nodata matches NaN cells."""
    values = np.asarray(values)
    if nodata is None:
        return np.zeros(values.shape, bool)
    if isinstance(nodata, float) and np.isnan(nodata):
        return np.isnan(values) if values.dtype.kind == "f" else np.zeros(values.shape, bool)
    return values == nodata


def exact_minmax(data: np.ndarray, nodata: float | None) -> tuple[float, float]:
    arr = np.asarray(data)
    valid = arr if nodata is None else arr[~is_nodata(arr, nodata)]
    if valid.size == 0:
        raise ValueError("no valid cells")
    return valid.min().item(), valid.max().item()


def stem_minus4(path: str | Path) -> str:
    s = str(path)
    if not s.lower().endswith(".tif"):
        raise ValueError(f"path must end in .tif: {s!r}")
    return s[:-4]
