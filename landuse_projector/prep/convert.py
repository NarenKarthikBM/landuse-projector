"""Conversion of rasters to unsigned char."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from landuse_projector.io.raster import Grid, exact_minmax, is_nodata, stem_minus4, write_raster


def low_byte(values: np.ndarray) -> np.ndarray:
    """Low byte of each value; floats are truncated toward zero first."""
    values = np.asarray(values)
    if values.dtype.kind == "f":
        return np.mod(np.trunc(values), 256.0).astype(np.uint8)
    return (values.astype(np.int64) & 255).astype(np.uint8)


def to_uchar(data: np.ndarray, nodata: float | None, band_max: float) -> np.ndarray:
    """One band to uint8 (255 = invalid)."""
    data = np.asarray(data)
    bad = is_nodata(data, nodata) | (data <= 0) | (data > band_max)
    if data.dtype.kind == "f":
        bad |= ~np.isfinite(data)
    out = low_byte(np.where(bad, 0, data))
    out[bad] = 255
    return out


def convert_to_uchar(in_path: str | Path, out_dir: str | Path) -> Path:
    """Write the uchar copy of all bands as ``<stem>_uint8.tif`` and return its path."""
    with rasterio.open(in_path) as ds:
        bands = ds.read()
        nodata = ds.nodata
        grid = Grid(ds.width, ds.height, ds.transform, ds.crs)
    top = exact_minmax(bands[0], nodata)[1]
    out = np.stack([to_uchar(b, nodata, top) for b in bands])
    name = Path(stem_minus4(in_path)).name + "_uint8.tif"
    return write_raster(Path(out_dir) / name, out, grid, "uint8", 255)
