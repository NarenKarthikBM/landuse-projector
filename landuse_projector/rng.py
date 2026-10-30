"""Uniform random streams."""
from __future__ import annotations

from typing import Literal, Protocol

import numpy as np

_GRID = 32767


class UniformStream(Protocol):
    def uniform(self, n: int) -> np.ndarray: ...       # n float64 values in [0, 1]


class Pcg64Uniform15:
    """PCG64 on the grid k / 32767."""

    def __init__(self, seed: int):
        self._gen = np.random.Generator(np.random.PCG64(seed))

    def uniform(self, n: int) -> np.ndarray:
        k = self._gen.integers(0, _GRID + 1, size=n, dtype=np.int64)
        return k / float(_GRID)


def make_stream(kind: Literal["pcg64"], seed: int) -> UniformStream:
    """Build a stream by name."""
    if kind == "pcg64":
        return Pcg64Uniform15(seed)
    raise ValueError(f"unknown stream kind: {kind!r}")
