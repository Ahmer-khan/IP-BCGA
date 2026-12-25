"""Path-oriented user-facing result, with both aligned objective matrices."""
from dataclasses import dataclass
import numpy as np
from ..core.result import Result


@dataclass(frozen=True)
class PathResult(Result):
    """A final ordered anchor path and the final evaluated population.

    X is the decision path, F (also F_ip) the two transformed objectives,
    F_ori the original objectives. Rows are aligned in anchor order, with
    the original current solution at index zero.
    """
    step_tolerance: float

    @property
    def path(self):
        """Ordered anchor Population, including original and IP objectives."""
        return self.opt

    @property
    def F_ip(self):
        return self.F

    @property
    def objective_scales(self):
        """Per-objective fixed reference scales; None for a single objective."""
        return self.algorithm.problem.objective_scales

    @property
    def normalized_aspiration(self):
        """All zeros for a multiobjective problem, None for a single objective."""
        return self.algorithm.problem.normalized_aspiration

    @property
    def F_normalized(self):
        """Original objectives on the ASF reference scale; None for single objective."""
        normalizer = self.algorithm.problem.objective_normalizer
        return None if normalizer is None else normalizer.transform(self.F_ori)

    @property
    def step_residuals(self):
        """Rule-wise signed residuals, aligned to path points; first row zero."""
        return self.path.get("step_residuals")

    @property
    def step_violations(self):
        """Rule-wise nonnegative violations, aligned to path points."""
        return self.path.get("step_violations")

    @property
    def transition_feasible(self):
        """Boolean array for actual transitions i -> i+1, excluding origin."""
        return np.all(self.step_violations[1:] <= self.step_tolerance, axis=1)

    @property
    def path_feasible(self):
        """Check both original constraints and the stored step diagnostics."""
        return bool(np.all(self.path.feasible) and np.all(self.transition_feasible))

    @property
    def n_steps(self):
        """Number of transitions, excluding the current solution."""
        return len(self.path)-1

    @classmethod
    def from_result(cls, result, *, step_tolerance):
        if result.opt is None or not len(result.opt):
            raise RuntimeError("IP-BCGA did not return a current-solution path")
        required = {"F_ori", "step_residuals", "step_violations", "anchor_order"}
        if not required <= result.opt.metadata.keys():
            raise RuntimeError("IP-BCGA path result is missing evaluation diagnostics")
        return cls(result.algorithm, result.pop, result.opt, result.n_gen,
                   result.n_eval, result.seed, result.exec_time, result.history,
                   step_tolerance)
