"""Internal algorithm lifecycle. Concrete selection and variation are not prescribed."""
from abc import ABC, abstractmethod
from numbers import Integral
import numpy as np
from .population import Population


class Algorithm(ABC):
    def setup(self, problem, rng):
        self.problem = problem
        self.rng = rng
        self.pop = None
        self.n_gen = 0

    @abstractmethod
    def ask(self, max_candidates=None):
        """Return one nonempty batch of unevaluated decision vectors."""

    @abstractmethod
    def tell(self, evaluated: Population):
        """Advance the state using the newly evaluated candidates."""

    def optimum(self, return_least_infeasible=False):
        """Default: feasible nondominated points from final population.

        Concrete IP algorithms may override this, including path extraction.
        """
        pop = self.pop
        if pop is None or len(pop) == 0:
            return None
        feasible = pop[pop.feasible]
        if not len(feasible):
            return pop[[int(np.argmin(pop.CV[:, 0]))]] if return_least_infeasible else None
        F = feasible.F
        if F.shape[1] == 1:
            return feasible[F[:, 0] == np.min(F[:, 0])]
        keep = np.ones(len(F), dtype=bool)
        for i, f in enumerate(F):
            keep[i] = not np.any(np.all(F <= f, axis=1) & np.any(F < f, axis=1))
        return feasible[keep]


class GeneticAlgorithm(Algorithm):
    """Reusable generational GA skeleton with three research-specific hooks."""

    def __init__(self, pop_size, n_offsprings=None):
        if not isinstance(pop_size, Integral) or pop_size < 1:
            raise ValueError("pop_size must be a positive integer")
        if n_offsprings is not None and (not isinstance(n_offsprings, Integral) or n_offsprings < 1):
            raise ValueError("n_offsprings must be a positive integer")
        self.pop_size = int(pop_size)
        self.n_offsprings = int(n_offsprings) if n_offsprings is not None else self.pop_size

    @abstractmethod
    def sample(self, n):
        """Create initial decision vectors."""

    @abstractmethod
    def mate(self, parents, n):
        """Select parents, vary and repair n candidate vectors."""

    @abstractmethod
    def survive(self, parents, offspring, n):
        """Select the next population from evaluated candidates."""

    def ask(self, max_candidates=None):
        n = self.pop_size if self.pop is None else self.n_offsprings
        if max_candidates is not None:
            n = min(n, max_candidates)
        X = self.sample(n) if self.pop is None else self.mate(self.pop, n)
        X = self.problem.validate(X)
        if len(X) != n:
            raise ValueError(f"Expected {n} candidates, received {len(X)}")
        return X

    def tell(self, evaluated):
        if self.pop is None:
            self.pop = evaluated
        else:
            self.pop = self.survive(self.pop, evaluated, self.pop_size)
        if not isinstance(self.pop, Population) or not 0 < len(self.pop) <= self.pop_size:
            raise ValueError("Survival must return a nonempty Population within pop_size")
