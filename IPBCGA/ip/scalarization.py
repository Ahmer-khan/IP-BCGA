"""Achievement scalarization from the supplied IP-BCGA implementation."""
import numpy as np
from .preferences import validate_preferences


def asf(F, z, w):
    """Compute max((F - z) / w) over base objectives for every candidate.

    Requires at least two base objectives. This primitive does not fit any
    scales: IP problem transformation supplies normalized F and a zero
    aspiration. No absolute value or weight renormalization is applied.
    """
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if F.ndim != 2 or F.shape[0] == 0 or F.shape[1] < 2 or not np.all(np.isfinite(F)):
        raise ValueError("F must be a finite nonempty matrix of at least two objectives")
    z, w = validate_preferences(F.shape[1], z, w)
    return np.max((F - z) / w, axis=1)
