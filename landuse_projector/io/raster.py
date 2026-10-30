"""Raster I/O: GTiff with no creation options by default."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.windows import Window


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


@dataclass(frozen=True)
class RasterInfo:
    grid: Grid
    nodata: float | None
    dtype: str
    count: int
    block_rows: int = 1     # rows of one internal block (tile or strip) of band 1


def raster_info(path: str | Path) -> RasterInfo:
    """Grid, nodata, data type, band count and block height from the header only."""
    with rasterio.open(path) as ds:
        return RasterInfo(Grid(ds.width, ds.height, ds.transform, ds.crs), ds.nodata,
                          ds.dtypes[0], ds.count, int(ds.block_shapes[0][0]))


def row_strips(height: int, rows: int):
    """``(r0, r1)`` row ranges of at most ``rows`` rows covering ``0..height``."""
    rows = max(1, int(rows))
    for r0 in range(0, height, rows):
        yield r0, min(height, r0 + rows)


STRIP_CELLS = 1 << 22      # cells per strip when a stage reads a raster block by block


def strip_rows(width: int, cells: int | None = None, multiple: int = 1) -> int:
    """Rows per strip so a strip holds about ``cells`` cells (default ``STRIP_CELLS``), rounded
    down to ``multiple``."""
    cells = STRIP_CELLS if cells is None else cells
    rows = max(1, cells // max(width, 1))
    multiple = max(1, int(multiple))
    return max(multiple, rows // multiple * multiple)


def read_rows(ds, r0: int, r1: int, band: int = 1) -> np.ndarray:
    """Rows ``r0..r1`` of one band of an open dataset."""
    return ds.read(band, window=Window(0, r0, ds.width, r1 - r0))


class RasterWriter:
    """A GeoTIFF written row block by row block (BigTIFF when it may pass 4 GB)."""

    def __init__(self, path: str | Path, grid: Grid, dtype: str, nodata: float | None,
                 count: int = 1, compress: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        opts = {"BIGTIFF": "IF_SAFER"}
        if compress is not None:
            opts["compress"] = compress
        self.dtype = dtype
        self._ds = rasterio.open(
            self.path, "w", driver="GTiff", width=grid.width, height=grid.height, count=count,
            dtype=dtype, crs=grid.crs, transform=grid.transform, nodata=nodata, **opts)

    def write(self, r0: int, data: np.ndarray, band: int = 1) -> None:
        data = np.asarray(data)
        self._ds.write(data.astype(self.dtype, copy=False), band,
                       window=Window(0, r0, data.shape[1], data.shape[0]))

    def close(self) -> Path:
        self._ds.close()
        return self.path

    def __enter__(self) -> RasterWriter:
        return self

    def __exit__(self, *exc) -> None:
        self._ds.close()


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
