import unittest
from copy import deepcopy
import numpy as np
from ipbcga import Problem, Termination
from ipbcga.optimize import minimize
from ipbcga.core import Evaluator, Population, OperatorGA
from ipbcga.operators import SBX, PM


def sample(problem, n, algorithm):
    return algorithm.rng.uniform(problem.xl, problem.xu, size=(n, problem.n_var))


def select(problem, pop, n, algorithm):
    assert "rank" in pop.metadata
    return algorithm.rng.integers(len(pop), size=(n, 2))


def survive(problem, pool, n, algorithm):
    order = np.lexsort((pool.F[:, 0], pool.CV[:, 0]))[:n]
    return pool[order].with_fields(rank=np.arange(len(order)))


class OperatorTests(unittest.TestCase):
    def problem(self):
        return Problem(3, xl=[0, -1, 2], xu=[1, 1, 2],
                       objective=lambda X: (X[:, :2]**2).sum(axis=1))

    def test_default_evaluation(self):
        p = Problem(2, 2, xl=0, xu=1, objective=lambda X: X)
        np.testing.assert_array_equal(p.evaluate([[0, 1]]), [[0, 1]])
        d = p.evaluate([[0, 1]], ["F", "G", "H"], return_as_dictionary=True)
        self.assertEqual(d["H"].shape, (1, 0))

    def test_constrained_evaluation(self):
        p = Problem(1, xl=0, xu=1, n_ieq_constr=1, objective=lambda X: X[:, 0],
                    inequalities=lambda X: X[:, 0]-0.5)
        f, g = p.evaluate([[1]])
        np.testing.assert_array_equal(f, [[1]])
        np.testing.assert_array_equal(g, [[0.5]])

    def test_population_metadata(self):
        pop = Evaluator().evaluate(self.problem(), [[0, 0, 2], [1, 0, 2]])
        ranked = pop.with_fields(rank=[1, 0], association=[[1, 0], [0, 1]])
        np.testing.assert_array_equal(ranked[1].get("rank"), [0])
        np.testing.assert_array_equal(Population.merge(ranked, ranked).get("rank"), [1, 0, 1, 0])
        self.assertNotIn("rank", Population.merge(ranked, pop).metadata)
        self.assertNotIn("rank", pop.metadata)
        np.testing.assert_array_equal(deepcopy(ranked).get("association"), ranked.get("association"))

    def test_sbx(self):
        p = self.problem()
        parents = np.tile(np.array([[[0.2, -0.5, 2], [0.8, 0.5, 2]]]), (100, 1, 1))
        X = SBX(prob=1, prob_var=1)(p, parents, np.random.default_rng(3))
        self.assertEqual(X.shape, (200, 3))
        p.validate(X)
        self.assertTrue(np.any(X != parents.reshape(-1, 3)))
        np.testing.assert_array_equal(X, SBX(prob=1, prob_var=1)(p, parents, np.random.default_rng(3)))
        np.testing.assert_array_equal(SBX(prob=0)(p, parents, np.random.default_rng(0)), parents.reshape(-1, 3))

    def test_pm(self):
        p = self.problem()
        X = np.tile([0.5, 0, 2], (100, 1))
        Y = PM(prob=1, prob_var=1)(p, X, np.random.default_rng(5))
        p.validate(Y)
        self.assertTrue(np.any(Y[:, :2] != X[:, :2]))
        np.testing.assert_array_equal(Y[:, 2], X[:, 2])
        np.testing.assert_array_equal(PM(prob=0)(p, X, np.random.default_rng(2)), X)

    def test_operator_ga(self):
        alg = OperatorGA(10, n_offsprings=7, sampling=sample, selection=select, survival=survive)
        r = minimize(self.problem(), alg, Termination(n_eval=26), seed=42, save_history=True)
        self.assertEqual(r.n_eval, 26)
        self.assertEqual([s.n_eval for s in r.history], [10, 17, 24, 26])
        np.testing.assert_array_equal(r.pop.get("rank"), np.arange(10))
        r2 = minimize(self.problem(), alg, Termination(n_eval=26), seed=42)
        np.testing.assert_array_equal(r.pop.X, r2.pop.X)
        self.assertEqual(r.algorithm.evaluator.n_eval, 26)

    def test_custom_termination(self):
        class CustomStop(Termination):
            def should_stop(self, algorithm):
                return algorithm.n_gen == 3
        alg = OperatorGA(10, sampling=sample, selection=select, survival=survive)
        r = minimize(self.problem(), alg, CustomStop(n_gen=100), seed=9)
        self.assertEqual(r.n_gen, 3)


if __name__ == "__main__":
    unittest.main()
