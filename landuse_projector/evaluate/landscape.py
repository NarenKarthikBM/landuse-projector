"""Per-class landscape metrics (patch count, mean patch area, LPI, edge density)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage


def landscape_metrics(lulc: np.ndarray, classes: Sequence[int], cell_area: float) -> dict[int, dict]:
    a = np.asarray(lulc)
    valid_cells = int(np.isin(a, list(classes)).sum())
    total_area = valid_cells * cell_area
    side = float(np.sqrt(cell_area))
    struct = np.ones((3, 3), dtype=int)
    out: dict[int, dict] = {}
    for c in classes:
        mask = a == c
        labelled, n = ndimage.label(mask, structure=struct)
        cells = int(mask.sum())
        largest = int(np.bincount(labelled.ravel())[1:].max()) if n else 0
        edges = int(np.count_nonzero(mask[:, 1:] != mask[:, :-1])
                    + np.count_nonzero(mask[1:, :] != mask[:-1, :]))
        out[int(c)] = {
            "patch_count": int(n),
            "mean_patch_area": (cells * cell_area / n) if n else 0.0,
            "largest_patch_index": (largest * cell_area / total_area * 100.0) if total_area else 0.0,
            "edge_density": (edges * side / (total_area / 10000.0)) if total_area else 0.0,
        }
    return out
