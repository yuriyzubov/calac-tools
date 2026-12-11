"""Test helpers: synthetic calcium traces."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def calcium(n: int, spikes: Sequence[tuple[int, float]], tau: float) -> NDArray[np.float64]:
    """Trace with an instant rise and an exponential fall exp(-t / tau) per spike."""
    t = np.arange(n, dtype=float)
    f = np.zeros(n)
    for s, a in spikes:
        f += np.where(t >= s, a * np.exp(-(t - s) / tau), 0.0)
    return f


def synthetic_traces(n_cells: int = 6, n: int = 400, seed: int = 0) -> NDArray[np.float64]:
    """Cells with two clear events each (tau 4.46 frames), small noise; last cell all NaN."""
    rng = np.random.default_rng(seed)
    x = np.stack(
        [
            1.0 + calcium(n, [(60 + 7 * i, 3.0), (250, 2.0)], 4.46) + rng.normal(0, 0.05, n)
            for i in range(n_cells)
        ]
    )
    x[-1] = np.nan
    return x
