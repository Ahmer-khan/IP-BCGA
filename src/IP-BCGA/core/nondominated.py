"""Ordinary nondominated sorting for base-constraint residual vectors only."""
import numpy as np


def nondominated_fronts(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite matrix of minimized criteria")
    n = len(values)
    dominated = [np.flatnonzero(np.all(values[i] <= values, axis=1) &
                               np.any(values[i] < values, axis=1)) for i in range(n)]
    incoming = np.zeros(n, dtype=int)
    for row in dominated:
        incoming[row] += 1
    remaining = np.ones(n, dtype=bool)
    fronts = []
    while remaining.any():
        front = np.flatnonzero(remaining & (incoming == 0))
        if not len(front):
            raise RuntimeError("Invalid dominance cycle")
        fronts.append(front)
        remaining[front] = False
        for i in front:
            incoming[dominated[i]] -= 1
    return tuple(fronts)
