"""Bounded random initialization containing the original current solution."""
from numbers import Integral
import numpy as np


class PathSampling:
    """The supplied PathSampling with a seeded, binary-aware implementation.

    Continuous candidates are uniform in the decision bounds. Binary
    candidates are drawn uniformly from their allowed bits (including fixed
    bits). In both cases the current solution replaces row zero. No base
    problem evaluation takes place during sampling.
    """

    def __init__(self, curr=None):
        # The fixed algorithm uses the transformed problem's authoritative
        # current solution; an explicit curr supports the original hook API.
        self.curr = None if curr is None else np.array(curr, copy=True)

    def __call__(self, problem, n_samples, algorithm):
        return self.do(problem, n_samples, algorithm.rng)

    def do(self, problem, n_samples, rng):
        if (not isinstance(n_samples, Integral) or isinstance(n_samples, (bool, np.bool_))
                or n_samples < 1):
            raise ValueError("n_samples must be a positive integer")
        current = getattr(problem, "current", None)
        if current is None:
            current = self.curr
        if current is None:
            raise ValueError("PathSampling requires a current solution")
        current = problem.validate(current)
        if len(current) != 1:
            raise ValueError("PathSampling requires exactly one current solution")
        if self.curr is not None and not np.array_equal(problem.validate(self.curr), current):
            raise ValueError("PathSampling current solution must match the IP problem's current solution")
        shape = (n_samples, problem.n_var)
        if problem.variable_type == "continuous":
            X = problem.xl + (problem.xu - problem.xl) * rng.random(shape)
        elif problem.variable_type == "binary":
            X = rng.integers(problem.xl.astype(np.int64),
                             problem.xu.astype(np.int64) + 1, size=shape)
        else:
            raise ValueError("Unsupported problem variable_type")
        X[0, :] = current[0]
        return problem.validate(X)
