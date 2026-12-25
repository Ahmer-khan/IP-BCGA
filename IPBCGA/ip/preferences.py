"""Validated dimensional contract for base-problem preferences."""
from numbers import Integral
import numpy as np

# An Innovation Path Problem always has two objectives, irrespective of
# the number of objectives in the original application problem.
IP_N_OBJ = 2


def validate_preferences(n_base_obj, z=None, w=None):
    """Return (z, w) as independent (1, n_base_obj) arrays for multiobjective input.

    Single-objective problems do not use ASF preference vectors; return
    (None, None), including if vectors were supplied. For multiobjective
    problems both vectors are required. Accept either a one-dimensional vector
    or a one-row matrix. The supplied ASF divides by w, so weights must be
    strictly positive. Do not renormalize them.
    """
    if not isinstance(n_base_obj, Integral) or isinstance(n_base_obj, bool) or n_base_obj < 1:
        raise ValueError("Number of base objectives must be a positive integer")
    if n_base_obj == 1:
        return None, None
    if z is None or w is None:
        raise ValueError("Multiobjective problems require both z and w")
    def vector(value, name):
        arr = np.asarray(value, dtype=float)
        if arr.shape not in ((n_base_obj,), (1, n_base_obj)):
            raise ValueError(f"{name} must have {n_base_obj} entries in one vector")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain finite values")
        return arr.reshape(1, n_base_obj).copy()
    z, w = vector(z, "z"), vector(w, "w")
    if np.any(w <= 0):
        raise ValueError("ASF weights must be strictly positive")
    return z, w
