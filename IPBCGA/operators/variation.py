"""Standalone variation operators for continuous and binary problems.

Standard SBX, polynomial mutation, two-point crossover and swap mutation
are implemented independently of pymoo. Exact historical random-stream and
parameter parity is not assumed.
"""
from dataclasses import dataclass
from typing import Protocol
import numpy as np


class Crossover(Protocol):
    """Optional custom operator: two parents and two children per mating."""

    def __call__(self, problem, parents: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
        """(n_matings, 2, n_var) -> (2*n_matings, n_var), pair-major order."""
        ...


class Mutation(Protocol):
    """Optional custom operator: one output for each input child."""

    def __call__(self, problem, X: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
        """(n_children, n_var) -> same shape."""
        ...


def _require_type(problem, expected):
    if problem.variable_type != expected:
        raise ValueError(f"This operator requires a {expected} problem")


def _parent_pairs(problem, parents):
    parents = np.asarray(parents)
    if (parents.ndim != 3 or parents.shape[1:] != (2, problem.n_var)
            or not len(parents)):
        raise ValueError("Parents must have shape (n_matings, 2, n_var), with at least one mating")
    return problem.validate(parents.reshape(-1, problem.n_var)).reshape(parents.shape)


def _check_probability(prob):
    if not np.isfinite(prob) or not 0 <= prob <= 1:
        raise ValueError("Probability must be finite and in [0, 1]")


def _check(eta, probability, *others):
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive and finite")
    for p in (probability, *others):
        if p is not None and (not np.isfinite(p) or not 0 <= p <= 1):
            raise ValueError("Probabilities must be in [0, 1]")


@dataclass(frozen=True)
class SBX:
    eta: float = 15
    prob: float = 0.9
    prob_var: float = 0.5

    def __post_init__(self):
        _check(self.eta, self.prob, self.prob_var)

    def __call__(self, problem, parents, rng):
        _require_type(problem, "continuous")
        parents = _parent_pairs(problem, parents).astype(float, copy=False)
        children = parents.copy()
        for i, pair in enumerate(parents):
            if rng.random() >= self.prob:
                continue
            for j in range(problem.n_var):
                if rng.random() >= self.prob_var:
                    continue
                low, high = sorted(pair[:, j])
                lower, upper = problem.xl[j], problem.xu[j]
                gap = high-low
                if gap <= 1e-14 or lower == upper:
                    continue
                u = rng.random()
                def spread(bound_distance):
                    beta = 1 + 2*bound_distance/gap
                    a = 2 - beta**(-(self.eta+1))
                    return ((u*a) if u <= 1/a else 1/(2-u*a))**(1/(self.eta+1))
                c1 = 0.5*(low+high-spread(low-lower)*gap)
                c2 = 0.5*(low+high+spread(upper-high)*gap)
                children[i, :, j] = [c1, c2] if rng.random() < 0.5 else [c2, c1]
        return np.clip(children.reshape(-1, problem.n_var), problem.xl, problem.xu)


@dataclass(frozen=True)
class PM:
    eta: float = 20
    prob: float = 0.9
    prob_var: float | None = None

    def __post_init__(self):
        _check(self.eta, self.prob, self.prob_var)

    def __call__(self, problem, X, rng):
        _require_type(problem, "continuous")
        Y = problem.validate(X).astype(float, copy=True)
        prob_var = min(0.5, 1/problem.n_var) if self.prob_var is None else self.prob_var
        for row in Y:
            if rng.random() >= self.prob:
                continue
            for j, (lo, hi) in enumerate(zip(problem.xl, problem.xu)):
                if hi == lo or rng.random() >= prob_var:
                    continue
                x = row[j]
                d1, d2 = (x-lo)/(hi-lo), (hi-x)/(hi-lo)
                u = rng.random()
                if u <= 0.5:
                    v = 2*u + (1-2*u)*(1-d1)**(self.eta+1)
                    delta = v**(1/(self.eta+1))-1
                else:
                    v = 2*(1-u) + 2*(u-0.5)*(1-d2)**(self.eta+1)
                    delta = 1-v**(1/(self.eta+1))
                row[j] = np.clip(x+delta*(hi-lo), lo, hi)
        return Y


@dataclass(frozen=True)
class TwoPointCrossover:
    """Exchange a contiguous segment between two binary parents.

    Probability is per mating. Two interior cut boundaries are sampled
    without replacement for n_var >= 3. With two bits, use the one available
    interior crossover point; with one bit, return unmodified copies.
    """
    prob: float = 0.9

    def __post_init__(self):
        _check_probability(self.prob)

    def __call__(self, problem, parents, rng):
        _require_type(problem, "binary")
        children = _parent_pairs(problem, parents).copy()
        if problem.n_var > 1:
            for pair in children:
                if rng.random() >= self.prob:
                    continue
                if problem.n_var == 2:
                    lo, hi = 1, 2
                else:
                    # Cut boundaries are integers in [1, n_var-1].
                    lo, hi = sorted(rng.choice(problem.n_var-1, 2, replace=False)+1)
                pair[:, lo:hi] = pair[::-1, lo:hi].copy()
        return children.reshape(-1, problem.n_var)


@dataclass(frozen=True)
class SwapMutation:
    """Swap one mutable 0 with one mutable 1 in each selected binary child.

    Probability is per child. A successful swap preserves that child's number
    of active bits, respects fixed bounds and changes exactly two positions.
    Rows without both mutable bit values remain unchanged.
    """
    prob: float = 0.9

    def __post_init__(self):
        _check_probability(self.prob)

    def __call__(self, problem, X, rng):
        _require_type(problem, "binary")
        Y = problem.validate(X).copy()
        mutable = problem.xl != problem.xu
        for row in Y:
            if rng.random() >= self.prob:
                continue
            zeros = np.flatnonzero(mutable & (row == 0))
            ones = np.flatnonzero(mutable & (row == 1))
            if len(zeros) and len(ones):
                row[rng.choice(zeros)] = 1
                row[rng.choice(ones)] = 0
        return Y


def default_variation(problem):
    """Create the default crossover/mutation pair for the declared type."""
    if problem.variable_type == "continuous":
        return SBX(), PM()
    if problem.variable_type == "binary":
        return TwoPointCrossover(), SwapMutation()
    raise ValueError("Unsupported problem variable_type")
