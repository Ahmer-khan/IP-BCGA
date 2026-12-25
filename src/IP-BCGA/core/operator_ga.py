"""Operator-composed GA used to migrate the current NSGA-II-based implementation."""
import numpy as np
from .algorithm import GeneticAlgorithm
from .population import Population
from ..operators.variation import default_variation


class OperatorGA(GeneticAlgorithm):
    """Generation lifecycle with custom initialization, selection and survival.

    Hook contracts are provisional until the research implementations are read.
    This is not a complete NSGA-II implementation: survival is supplied.
    """
    def __init__(self, pop_size, *, sampling, selection, survival,
                 n_offsprings=None, crossover=None, mutation=None):
        super().__init__(pop_size, n_offsprings)
        self.sampling = sampling
        self.selection = selection
        self.survival = survival
        for name, operator in (("crossover", crossover), ("mutation", mutation)):
            if operator is not None and not callable(operator):
                raise TypeError(f"{name} must be a callable operator or None")
        # Keep overrides distinct from resolved runtime defaults so a reused
        # algorithm can still choose defaults for a different problem type.
        self._crossover_override = self.crossover = crossover
        self._mutation_override = self.mutation = mutation

    def setup(self, problem, rng):
        super().setup(problem, rng)
        crossover, mutation = default_variation(problem)
        self.crossover = crossover if self._crossover_override is None else self._crossover_override
        self.mutation = mutation if self._mutation_override is None else self._mutation_override

    def sample(self, n):
        return self.sampling(self.problem, n, self)

    def mate(self, parents, n):
        n_matings = (n+1)//2
        indices = np.asarray(self.selection(self.problem, parents, n_matings, self))
        if (indices.shape != (n_matings, 2) or indices.dtype.kind not in "iu"
                or np.any(indices < 0) or np.any(indices >= len(parents))):
            raise ValueError("Selection must return valid integer parent pairs")
        shape = (2*n_matings, self.problem.n_var)

        def validate_children(children, name):
            children = np.asarray(children)
            if children.shape != shape:
                raise ValueError(f"{name} must return shape {shape}, got {children.shape}")
            try:
                return self.problem.validate(children)
            except ValueError as exc:
                raise ValueError(f"{name} returned invalid decision vectors: {exc}") from exc

        children = validate_children(
            self.crossover(self.problem, parents.X[indices], self.rng), "Crossover")
        children = validate_children(
            self.mutation(self.problem, children.copy(), self.rng), "Mutation")
        return children[:n]

    def survive(self, parents, offspring, n):
        return self.survival(self.problem, Population.merge(parents, offspring), n, self)

    def tell(self, evaluated):
        if self.pop is None:
            # NSGA-II-style initialization also assigns ranks/associations.
            self.pop = self.survival(self.problem, evaluated, len(evaluated), self)
            if not isinstance(self.pop, Population) or not 0 < len(self.pop) <= len(evaluated):
                raise ValueError("Initial survival must return a valid evaluated Population")
        else:
            super().tell(evaluated)
