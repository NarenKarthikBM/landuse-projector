"""Land expansion maps."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rasterio

from landuse_projector.io.raster import (
    RasterWriter,
    is_nodata,
    raster_info,
    read_raster,
    read_rows,
    row_strips,
    strip_rows,
    write_raster,
)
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
    large: bool = False,
) -> list[Path]:
    """Land expansion map between consecutive land-use maps.

    Two maps write exactly ``out_path``; more write ``<stem>_<k>to<k+1>.tif`` beside it.
    ``large`` reads and writes row strips (the same pixels, never a full map in memory).
    """
    if len(paths) < 2:
        raise ValueError("need at least two land-use maps")
    if large:
        return _land_expansion_strips(paths, out_path, edge_offbyone)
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


def _ok(data: np.ndarray, nodata: float | None, dtype: str) -> np.ndarray:
    if nodata is not None and dtype == "uint8":
        nodata = int(nodata) & 255
    ok = ~is_nodata(data, nodata)
    if data.dtype.kind == "f":
        ok &= np.isfinite(data)
    return ok


def _land_expansion_strips(paths, out_path, edge_offbyone: bool) -> list[Path]:
    infos = [raster_info(p) for p in paths]
    for i in infos[1:]:
        if not i.grid.same_as(infos[0].grid):
            raise ValueError("land-use maps are not on the same grid")
    grid = infos[0].grid
    h, w = grid.height, grid.width
    step = strip_rows(w)
    dss = [rasterio.open(p) for p in paths]
    try:
        # Pass 1: each map's valid min and max (the range _valid keeps).
        ranges = []
        for ds, info in zip(dss, infos, strict=True):
            lo = hi = None
            for r0, r1 in row_strips(h, step):
                a = read_rows(ds, r0, r1)
                v = a[_ok(a, info.nodata, info.dtype)]
                if v.size:
                    lo = v.min() if lo is None else min(lo, v.min())
                    hi = v.max() if hi is None else max(hi, v.max())
            ranges.append((lo, hi))

        def rows(r0: int, r1: int) -> list[np.ndarray]:
            """Expansion rows r0..r1 for every consecutive pair, before the edge rule."""
            data = [read_rows(ds, r0, r1) for ds in dss]
            valid = []
            for a, info, (lo, hi) in zip(data, infos, ranges, strict=True):
                ok = _ok(a, info.nodata, info.dtype)
                valid.append(ok & (a >= lo) & (a <= hi) if lo is not None else ok)
            all_valid = np.logical_and.reduce(valid)
            out = []
            for k in range(len(data) - 1):
                a, b = data[k], data[k + 1]
                res = np.where(a == b, 0, low_byte(b)).astype(np.uint8)
                res[~all_valid] = 255
                out.append(res)
            return out

        out_path = Path(out_path)
        targets = [out_path if len(paths) == 2 else
                   out_path.with_name(f"{out_path.stem}_{k + 1}to{k + 2}{out_path.suffix}")
                   for k in range(len(paths) - 1)]
        writers = [RasterWriter(t, grid, "uint8", 255) for t in targets]
        try:
            for r0, r1 in row_strips(h, step):
                ext = min(h, r1 + 1) if edge_offbyone else r1
                blocks = rows(r0, ext)
                for wr, res in zip(writers, blocks, strict=True):
                    if edge_offbyone:
                        part = res[:r1 - r0].copy()
                        # Edge rule (_edge): last column from the next row's first cell, except the
                        # last two rows; the last row is 255.
                        part[:, -1] = 255
                        upto = min(r1, h - 2) - r0
                        if upto > 0:
                            part[:upto, -1] = res[1:upto + 1, 0]
                        if r1 == h:
                            part[-1, :] = 255
                        res = part
                    wr.write(r0, res)
        finally:
            paths_out = [wr.close() for wr in writers]
    finally:
        for ds in dss:
            ds.close()
    return paths_out
