"""Count candidate evaluations and construct an evaluated population."""
import numpy as np
from .population import Population


class Evaluator:
    def __init__(self):
        self.n_eval = 0

    def evaluate(self, problem, X):
        X = problem.validate(X)
        values = problem.evaluate(X, list(problem.evaluation_dimensions), return_as_dictionary=True)
        G, H = values["G"], values["H"]
        CV = (np.maximum(G, 0).sum(axis=1) +
              np.maximum(np.abs(H) - problem.equality_tolerance, 0).sum(axis=1))
        self.n_eval += len(X)
        return Population(X, values["F"], G, H, CV[:, None],
                          metadata={name: values[name] for name in problem.extra_outputs})
