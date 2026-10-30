"""Land expansion maps."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from landuse_projector.io.raster import is_nodata, read_raster, write_raster
from landuse_projector.prep.convert import low_byte


def _valid(data: np.ndarray, nodata: float | None, dtype: str) -> np.ndarray:
    """Cells that are not nodata and lie within the exact min to max."""
    if nodata is not None and dtype == "uint8":
        nodata = int(nodata) & 255
    ok = ~is_nodata(data, nodata)
    if data.dtype.kind == "f":
        ok &= np.isfinite(data)
    if not ok.any():
        return ok
    vals = data[ok]
    return ok & (data >= vals.min()) & (data <= vals.max())


def land_expansion(
    paths: Sequence[str | Path],
    out_path: str | Path,
    edge_offbyone: bool = True,
) -> list[Path]:
    """Land expansion map between consecutive land-use maps.

    Two maps write exactly ``out_path``; more write ``<stem>_<k>to<k+1>.tif`` beside it.
    """
    if len(paths) < 2:
        raise ValueError("need at least two land-use maps")
    rasters = [read_raster(p) for p in paths]
    for r in rasters[1:]:
        if not r.grid.same_as(rasters[0].grid):
            raise ValueError("land-use maps are not on the same grid")
    valid = [_valid(r.data, r.nodata, r.dtype) for r in rasters]
    all_valid = np.logical_and.reduce(valid)
    height, width = rasters[0].data.shape
    out_path = Path(out_path)
    outs = []
    for k in range(len(rasters) - 1):
        a, b = rasters[k].data, rasters[k + 1].data
        res = np.where(a == b, 0, low_byte(b)).astype(np.uint8)
        res[~all_valid] = 255
        if edge_offbyone:
            res = _edge(res)
        path = out_path if len(rasters) == 2 else \
            out_path.with_name(f"{out_path.stem}_{k + 1}to{k + 2}{out_path.suffix}")
        outs.append(write_raster(path, res, rasters[0].grid, "uint8", 255))
    return outs


def _edge(res: np.ndarray) -> np.ndarray:
    """Edge rule: last row 255, last column read from the next row's first cell."""
    out = res.copy()
    height = res.shape[0]
    out[:, -1] = 255
    if height > 2:
        out[: height - 2, -1] = res[1: height - 1, 0]
    out[-1, :] = 255
    return out
