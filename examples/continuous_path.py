"""User-defined constrained multiobjective example; not a bundled benchmark."""
import numpy as np
from ipbcga import Problem, Termination, MinimumRadialProgress, minimize


def main():
    problem = Problem(
        4, n_obj=3, xl=0, xu=1,
        objective=lambda X: np.column_stack((
            6-X.sum(axis=1), 7-(X**2).sum(axis=1), 5-X[:, 0])),
        n_ieq_constr=1, inequalities=lambda X: X.sum(axis=1)-2.5,
    )
    res = minimize(
        problem=problem, current=np.zeros(4),
        z=[0, 0, 0], w=[0.5, 0.3, 0.2],
        step_constraints=MinimumRadialProgress(0.15),
        pop_size=30, termination=Termination(n_gen=8, n_eval=240), seed=1,
    )
    print("Decision path:\n", res.X)
    print("IPP objectives:\n", res.F_ip)
    print("Original objectives:\n", res.F_ori)
    print("Steps:", res.n_steps, "Feasible:", res.path_feasible, "Evaluations:", res.n_eval)
    return res


if __name__ == "__main__":
    main()
