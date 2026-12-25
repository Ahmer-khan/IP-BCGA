"""User-defined binary example with an equality step constraint."""
import numpy as np
from ipbcga import Problem, StepConstraints, MinimumRadialProgress, minimize


class ExactAdditions:
    """Require a specific number of 0->1 changes between consecutive designs."""
    def __init__(self, delta):
        self.delta = delta

    def calculate(self, x_a, f_a, x_p, f_p):
        changes = np.count_nonzero((x_a == 0) & (x_p == 1))
        cv = self.delta-changes
        return cv, abs(cv), changes


def main():
    problem = Problem(
        8, xl=0, xu=1, variable_type="binary",
        objective=lambda X: 9-X.sum(axis=1),
        n_ieq_constr=1, inequalities=lambda X: X.sum(axis=1)-6,
    )
    rules = StepConstraints(
        [ExactAdditions(1), MinimumRadialProgress(0.1)], directed_index=0)
    res = minimize(
        problem=problem, current=np.zeros(8, dtype=int), step_constraints=rules,
        pop_size=35, termination=("n_gen", 5), seed=9,
    )
    print("Decision path:\n", res.X)
    print("IPP objectives:\n", res.F_ip)
    print("Original objectives:\n", res.F_ori)
    print("Transition feasibility:", res.transition_feasible)
    return res


if __name__ == "__main__":
    main()
