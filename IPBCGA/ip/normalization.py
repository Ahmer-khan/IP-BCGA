"""Bound-based min-max normalization without an external scaler dependency."""
import numpy as np


class BoundsNormalizer:
    """Fit once from variable bounds; transform decision vectors to bound units.

    Coordinates whose upper and lower bounds are identical are fixed, and
    contribute zero to normalized distances.
    """
    def __init__(self, xl, xu):
        xl, xu = np.asarray(xl, dtype=float), np.asarray(xu, dtype=float)
        if (xl.ndim != 1 or xu.shape != xl.shape or len(xl) == 0
                or not np.all(np.isfinite(xl)) or not np.all(np.isfinite(xu))
                or np.any(xu < xl)):
            raise ValueError("Normalization requires matching finite ordered bound vectors")
        width = xu-xl
        if not np.all(np.isfinite(width)):
            raise ValueError("Normalization bound ranges must be finite")
        self.xl = xl.copy()
        self.xu = xu.copy()
        self.width = width
        for v in (self.xl, self.xu, self.width):
            v.setflags(write=False)

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if (X.ndim != 2 or X.shape[1] != len(self.xl)
                or len(X) == 0 or not np.all(np.isfinite(X))):
            raise ValueError("X must contain finite decision vectors matching the bounds")
        if np.any(X < self.xl) or np.any(X > self.xu):
            raise ValueError("Cannot normalize decision variables outside the provided bounds")
        return np.divide(X-self.xl, self.width, out=np.zeros_like(X), where=self.width > 0)


def distance_from_current(current, X, normalizer):
    """Vectorized Euclidean distance after normalizing both current and X."""
    curr = normalizer.transform(current)
    if len(curr) != 1:
        raise ValueError("current must be exactly one decision vector")
    return np.linalg.norm(normalizer.transform(X)-curr, axis=1)


class AspirationNormalizer:
    """Fixed objective-wise reference scales, not population min-max scaling.

    Given original aspiration z and current objectives f_c, transform
    F to (F-z)/abs(f_c-z). A zero current gap uses the largest absolute
    aspiration gap in the first evaluated batch. If that gap is also zero,
    use one original objective unit, warn, and keep the scale fixed.
    """
    def __init__(self, aspiration, current_objectives, initial_objectives):
        import warnings

        z = np.asarray(aspiration, dtype=float).reshape(1, -1)
        fc = np.asarray(current_objectives, dtype=float).reshape(1, -1)
        initial = np.asarray(initial_objectives, dtype=float)
        if (not z.size or fc.shape != z.shape or initial.ndim != 2
                or initial.shape[1] != z.shape[1] or not len(initial)
                or not all(np.isfinite(a).all() for a in (z, fc, initial))):
            raise ValueError("Objective normalization requires matching finite objective vectors and an initial batch")
        with np.errstate(over="ignore"):
            scale = np.abs(fc - z)
            fallback = np.max(np.abs(initial - z), axis=0, keepdims=True)
        if not np.isfinite(scale).all() or not np.isfinite(fallback).all():
            raise ValueError("Objective normalization gaps must be finite")
        zero = scale == 0
        scale = np.where(zero, fallback, scale)
        unobserved = scale == 0
        if np.any(unobserved):
            indices = np.flatnonzero(unobserved[0]).tolist()
            warnings.warn(
                f"Objectives {indices} equal their aspiration throughout initialization; "
                "using one original objective unit as their fixed normalization scale.",
                RuntimeWarning, stacklevel=2)
            scale[unobserved] = 1.
        self.aspiration = z.copy()
        self.current_objectives = fc.copy()
        self.scale = scale
        for v in (self.aspiration, self.current_objectives, self.scale):
            v.setflags(write=False)

    def transform(self, F):
        F = np.asarray(F, dtype=float)
        if F.ndim == 1:
            F = F.reshape(1, -1)
        if (F.ndim != 2 or F.shape[1] != self.scale.shape[1]
                or not np.isfinite(F).all()):
            raise ValueError("Objective vectors must be finite and match the aspiration dimensions")
        with np.errstate(over="ignore", invalid="ignore"):
            values = (F - self.aspiration) / self.scale
        if not np.isfinite(values).all():
            raise ValueError("Normalized objective values must be finite")
        return values
