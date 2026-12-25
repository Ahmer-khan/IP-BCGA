"""Development-only example. This is NOT the IP-BCGA algorithm."""
import numpy as np
from ipbcga import Problem
from ipbcga.optimize import minimize
from ipbcga.core import GeneticAlgorithm, Population


class DemoBinaryGA(GeneticAlgorithm):
    def sample(self, n):
        return self.rng.integers(0, 2, size=(n, self.problem.n_var))

    def mate(self, parents, n):
        a, b = self.rng.integers(len(parents), size=(2, n))
        mask = self.rng.random((n, self.problem.n_var)) < 0.5
        X = np.where(mask, parents.X[a], parents.X[b])
        flip = self.rng.random(X.shape) < 1 / self.problem.n_var
        return np.logical_xor(X, flip).astype(int)

    def survive(self, parents, offspring, n):
        pool = Population.merge(parents, offspring)
        order = np.lexsort((pool.F[:, 0], pool.CV[:, 0]))
        return pool[order[:n]]


def demo():
    problem = Problem(n_var=12, xl=0, xu=1, n_obj=1, n_ieq_constr=1,
                      variable_type="binary",
                      objective=lambda X: -X.sum(axis=1),
                      inequalities=lambda X: X.sum(axis=1) - 5)
    return minimize(problem, DemoBinaryGA(pop_size=24),
                    ("n_gen", 20), seed=42)


if __name__ == "__main__":
    result = demo()
    print("Demo optimum:", result.X[0], "objective:", result.F[0, 0])
    print("Evaluations:", result.n_eval)
