"""The fixed standalone IP-BCGA algorithm composition."""
from ..core.operator_ga import OperatorGA
from ..ip.problem import InnovationPathProblem
from ..ip.sampling import PathSampling
from ..ip.selection import PathSelection
from ..ip.survival import RankCrowdingAndAssociation
from ..ip.path import ordered_path


class IPBCGA(OperatorGA):
    """Use the research sampling, parent selection, ranking and survival.

    Custom crossover and mutation are application-level extension points.
    The public API constructs this algorithm internally.
    """

    def __init__(self, step_constraints, *, pop_size=100, n_offsprings=None,
                 alpha=0.15, pressure=5, stable_generations=5,
                 anchor_tolerance=1e-4, performance_scale=None,
                 crossover=None, mutation=None):
        super().__init__(
            pop_size,
            n_offsprings=n_offsprings,
            sampling=PathSampling(),
            selection=PathSelection(alpha, pressure, stable_generations=stable_generations),
            survival=RankCrowdingAndAssociation(
                step_constraints, alpha, stable_generations=stable_generations,
                anchor_tolerance=anchor_tolerance, performance_scale=performance_scale),
            crossover=crossover,
            mutation=mutation,
        )

    def setup(self, problem, rng):
        if not isinstance(problem, InnovationPathProblem):
            raise TypeError("IPBCGA requires a transformed InnovationPathProblem")
        problem.reset_objective_normalization()
        super().setup(problem, rng)

    def optimum(self, return_least_infeasible=False):
        # A feasible current solution is an invariant; no alternative
        # least-infeasible optimum or ordinary Pareto-front extraction is used.
        if self.pop is None:
            return None
        return ordered_path(self.pop)
