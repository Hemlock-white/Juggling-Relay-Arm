"""The 27 throw cells: 3 x 3 landing cells times 3 flight-time ranges. Same split as my_specs/juggling_catch/throw.ttl."""

from __future__ import annotations

import numpy as np

from .config import FULL_RANGE, ThrowRange

BINS = (3, 3, 3)


def cell_range(k: int, full: ThrowRange = FULL_RANGE) -> ThrowRange:
    """The part of ``full`` that belongs to cell k = (t * ny + y) * nx + x."""
    nx, ny, _ = BINS
    indices = (k % nx, (k // nx) % ny, k // (nx * ny))
    bounds = []
    for (lo, hi), n, i in zip((full.x, full.y, full.flight_time), BINS, indices):
        width = (hi - lo) / n
        bounds.append((lo + i * width, lo + (i + 1) * width))
    return ThrowRange(*bounds)


def cell_of(throw_vector, full: ThrowRange = FULL_RANGE) -> int | None:
    index = []
    for v, (lo, hi), n in zip(throw_vector, (full.x, full.y, full.flight_time), BINS):
        if not lo <= v <= hi:
            return None
        index.append(min(int((v - lo) / (hi - lo) * n), n - 1))
    nx, ny, _ = BINS
    return (index[2] * ny + index[1]) * nx + index[0]


def balanced_cells(episodes: int, seed: int = 0) -> list[int]:
    """Which cell each episode aims at: every cell equally often, in random order."""
    cells = np.prod(BINS)
    order = np.random.default_rng(seed).permutation(np.resize(np.arange(cells), episodes))
    return [int(k) for k in order]
