"""Keep only lasting change in a series of dated land-use maps."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from landuse_projector.io.raster import is_nodata, read_raster, stem_minus4, write_raster


def persistent_change(maps: Sequence[np.ndarray], nodata: float | None,
                      min_years: int) -> list[np.ndarray]:
    """Undo changes that do not last ``min_years`` consecutive maps.

    A change at map t counts only if maps t..t+min_years-1 all hold the new class (the first
    map with the new class counts as year one). Unconfirmed changes are undone, so a change in
    the last ``min_years - 1`` maps is always undone. Nodata gives nodata in that output map;
    the cell's state carries over, and nodata inside a window breaks the confirmation. A cell
    that is nodata in every map so far adopts its first valid class without confirmation.
    Use only maps up to the simulation start year (never later ones, never the holdout).
    """
    if min_years < 1:
        raise ValueError(f"min_years must be at least 1, got {min_years}")
    arrs = [np.asarray(m) for m in maps]
    n = len(arrs)
    if min_years == 1 or n == 0:
        return [a.copy() for a in arrs]
    valid = [~is_nodata(a, nodata) for a in arrs]
    state = arrs[0].copy()
    valid_state = valid[0].copy()
    out = [arrs[0].copy()]
    for t in range(1, n):
        cur = arrs[t]
        if t + min_years - 1 <= n - 1:
            confirmed = valid[t] & (cur != state)
            for k in range(1, min_years):
                confirmed &= valid[t + k] & (arrs[t + k] == cur)
            state = np.where(confirmed, cur, state)
        fresh = valid[t] & ~valid_state
        state = np.where(fresh, cur, state)
        valid_state |= valid[t]
        res = state.copy()
        res[~valid[t]] = cur[~valid[t]]
        out.append(res)
    return out


def persistent_change_files(paths: Sequence[Path], min_years: int, out_dir: Path) -> list[Path]:
    """Filter a series of map files; writes ``<stem>_persistent.tif`` per map into ``out_dir``."""
    rasters = []
    for p in paths:
        r = read_raster(Path(p))
        if rasters and not r.grid.same_as(rasters[0].grid):
            raise ValueError(f"{Path(p).name} is not on the same grid as {Path(paths[0]).name}")
        rasters.append(r)
    if not rasters:
        raise ValueError("no maps given")
    first = rasters[0]
    filtered = persistent_change([r.data for r in rasters], first.nodata, min_years)
    return [write_raster(Path(out_dir) / (stem_minus4(Path(p).name) + "_persistent.tif"),
                         f, first.grid, first.dtype, first.nodata)
            for p, f in zip(paths, filtered, strict=True)]


def changed_cells(maps: Sequence[np.ndarray], nodata: float | None) -> list[int]:
    """Cells that differ between each consecutive pair of maps (both cells valid)."""
    arrs = [np.asarray(m) for m in maps]
    counts = []
    for a, b in zip(arrs[:-1], arrs[1:], strict=True):
        ok = ~is_nodata(a, nodata) & ~is_nodata(b, nodata)
        counts.append(int(((a != b) & ok).sum()))
    return counts


def change_counts_files(paths: Sequence[Path]) -> list[int]:
    """`changed_cells` for a series of map files (nodata from the first file)."""
    rasters = [read_raster(Path(p)) for p in paths]
    if not rasters:
        return []
    return changed_cells([r.data for r in rasters], rasters[0].nodata)
