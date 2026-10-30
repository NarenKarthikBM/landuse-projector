"""PNG snapshots and GIFs of land-use maps (the ``viz`` extra: matplotlib, Pillow).

matplotlib and Pillow are imported inside the functions, so the package imports without them.
Figures are drawn with the Agg canvas directly (no pyplot, no display needed).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_NEED_VIZ = "snapshots need the viz extra: pip install 'landuse-projector[viz]'"

# ColorBrewer "Paired" (12-class qualitative). Class code c gets entry (c - 1) % 12.
PALETTE = ["#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c",
           "#fdbf6f", "#ff7f00", "#cab2d6", "#6a3d9a", "#ffff99", "#b15928"]


def class_color(code: int) -> str:
    """Fixed colour for a class code; the same code always gets the same colour."""
    return PALETTE[(int(code) - 1) % len(PALETTE)]


def save_snapshot(lulc: np.ndarray, classes: dict[int, str], path, title: str = "") -> Path:
    """Draw ``lulc`` (class codes; anything not in ``classes``, e.g. nodata, is white) to a PNG."""
    try:
        from matplotlib.colors import ListedColormap
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch
    except ImportError:
        raise ImportError(_NEED_VIZ) from None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(lulc)
    codes = sorted(classes)
    # index 0 = white (nodata / unlisted), index i+1 = codes[i]
    lookup = np.zeros(int(max([int(arr.max(initial=0))] + codes)) + 1, dtype=np.int64)
    for i, c in enumerate(codes):
        lookup[c] = i + 1
    idx = np.where((arr >= 0) & (arr < lookup.size), lookup[np.clip(arr, 0, lookup.size - 1)], 0)
    cmap = ListedColormap(["#ffffff"] + [class_color(c) for c in codes])

    fig = Figure(figsize=(6, 5), dpi=100)
    ax = fig.subplots()
    ax.imshow(idx, cmap=cmap, vmin=0, vmax=len(codes), interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    ax.legend(handles=[Patch(facecolor=class_color(c), edgecolor="0.3", label=classes[c])
                       for c in codes],
              loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.savefig(path, format="png", bbox_inches="tight", facecolor="white")
    return path


def make_gif(pngs: list[Path], path, fps: float = 2.0) -> Path:
    """Join PNG files into an endlessly looping GIF at ``fps`` frames per second."""
    try:
        from PIL import Image
    except ImportError:
        raise ImportError(_NEED_VIZ) from None
    if not pngs:
        raise ValueError("make_gif needs at least one PNG")
    if fps <= 0:
        raise ValueError("fps must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for p in pngs:
        with Image.open(p) as im:
            frames.append(im.convert("RGB"))
    # frames may differ in size (tight bbox); pad to the largest on white
    w = max(f.width for f in frames)
    h = max(f.height for f in frames)
    padded = []
    for f in frames:
        canvas = Image.new("RGB", (w, h), "white")
        canvas.paste(f, (0, 0))
        padded.append(canvas)
    padded[0].save(path, format="GIF", save_all=True, append_images=padded[1:],
                   duration=max(1, round(1000 / fps)), loop=0)
    return path


class SnapshotWriter:
    """CARS ``on_iteration`` callback: a PNG every ``every`` iterations, the final map, a GIF.

    Files are ``iter_<k>.png`` in ``folder``, k counting iterations over all stages of the run.
    Call ``finish()`` after the run; it writes the final map and the GIF.
    """

    def __init__(self, folder, classes: dict[int, str], every: int, gif: bool = True) -> None:
        self.folder = Path(folder)
        self.classes = classes
        self.every = every
        self.gif = gif
        self.pngs: list[Path] = []
        self._k = 0
        self._last: tuple[int, int, np.ndarray] | None = None   # (k, stage, map copy)

    def _write(self, k: int, stage: int, arr: np.ndarray) -> None:
        p = save_snapshot(arr, self.classes, self.folder / f"iter_{k}.png",
                          title=f"stage {stage}, iteration {k}")
        self.pngs.append(p)

    def __call__(self, state) -> None:
        self._k += 1
        if self._k % self.every == 0:
            self._write(self._k, state.stage, state.map)
            self._last = None
        else:
            self._last = (self._k, state.stage, np.array(state.map))

    def finish(self) -> Path | None:
        if self._last is not None:
            self._write(*self._last)
            self._last = None
        if self.gif and self.pngs:
            return make_gif(self.pngs, self.folder / "run.gif")
        return None
