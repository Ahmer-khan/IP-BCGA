"""Standalone optimization driver."""
from copy import deepcopy
from time import perf_counter
import numpy as np
from .core.evaluator import Evaluator
from .core.result import Iteration, Result
from .core.termination import as_termination


def minimize(problem, algorithm, termination=None, *, seed=None, verbose=False,
             callback=None, save_history=False, return_least_infeasible=False):
    """Run an algorithm with private state, evaluation accounting and strict limits.

    Generation 1 evaluates initialization. Callbacks receive Iteration records.
    All Result.X and Result.F outputs are 2D, even for a single optimum.
    """
    start = perf_counter()
    stop = deepcopy(as_termination(termination))
    if seed is None:
        seed = int(np.random.SeedSequence().entropy)
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    algorithm = deepcopy(algorithm)
    algorithm.setup(problem, np.random.default_rng(seed))
    evaluator = Evaluator()
    algorithm.evaluator = evaluator
    history = []
    while not stop.reached(algorithm.n_gen, evaluator.n_eval):
        remaining = stop.remaining(evaluator.n_eval)
        X = problem.validate(algorithm.ask(remaining))
        if remaining is not None and len(X) > remaining:
            raise ValueError("Algorithm exceeds remaining evaluation budget")
        evaluated = evaluator.evaluate(problem, X)
        algorithm.tell(evaluated)
        algorithm.n_gen += 1
        state = Iteration(algorithm.n_gen, evaluator.n_eval, algorithm.pop)
        if save_history:
            history.append(state)
        if callback is not None:
            callback(state)
        if verbose:
            print(f"gen={state.n_gen:4d} eval={state.n_eval:6d} "
                  f"feasible={int(state.population.feasible.sum()):4d}")
        if stop.should_stop(algorithm):
            break
    return Result(algorithm, algorithm.pop, algorithm.optimum(return_least_infeasible),
                  algorithm.n_gen, evaluator.n_eval, seed, perf_counter() - start,
                  tuple(history))
