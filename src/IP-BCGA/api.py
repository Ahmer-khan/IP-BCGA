"""Public entry point for the fixed IP-BCGA optimizer."""
from .algorithms import IPBCGA
from .core.problem import Problem
from .ip.problem import InnovationPathProblem
from .ip.result import PathResult
from .optimize import minimize as _run


def minimize(problem: Problem, *, current, step_constraints, z=None, w=None,
             pop_size=100, n_offsprings=None, alpha=0.15, pressure=5,
             termination=None, seed=None, verbose=False, save_history=False,
             callback=None, crossover=None, mutation=None, stable_generations=5,
             anchor_tolerance=1e-4, performance_scale=None) -> PathResult:
    """Solve the innovation path problem using fixed IP-BCGA.

    Supply a base Problem, a feasible current decision vector and one
    transition rule or a configured StepConstraints object. Multiobjective
    base problems also need aspiration z in original objective units and
    preference weights w. ASF uses aspiration/current-normalized objectives
    with a zero normalized aspiration; the scales are frozen on the first batch.
    The type-aware crossover and mutation may be overridden independently.

    termination accepts ("n_gen", N), ("n_eval", N), or Termination(n_gen=...,
    n_eval=...) and stops at the first limit. Default: 100 generations.
    All candidate evaluations including the initialization count toward
    the evaluation budget.

    result.X, result.F_ip (also result.F), result.F_ori and constraint
    diagnostics are aligned to the final ordered anchor path. No target
    solution is required or accepted, and the result extraction does not
    perform additional objective/constraint evaluations.
    """
    if isinstance(problem, InnovationPathProblem):
        raise TypeError("Supply the original base Problem, not an already transformed IP problem")
    ip_problem = InnovationPathProblem(problem, current, z=z, w=w)
    algorithm = IPBCGA(step_constraints, pop_size=pop_size,
                       n_offsprings=n_offsprings, alpha=alpha, pressure=pressure,
                       stable_generations=stable_generations,
                       anchor_tolerance=anchor_tolerance,
                       performance_scale=performance_scale,
                       crossover=crossover, mutation=mutation)
    result = _run(ip_problem, algorithm, termination, seed=seed, verbose=verbose,
                  callback=callback, save_history=save_history)
    return PathResult.from_result(result,
                                  step_tolerance=result.algorithm.survival.sorter.steps.tolerance)
