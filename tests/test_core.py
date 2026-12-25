import unittest
import numpy as np
from ipbcga import Problem, ElementwiseProblem, Termination
from ipbcga.optimize import minimize
from ipbcga.core import Algorithm, Evaluator, Population
from examples.engine_smoke_test import DemoBinaryGA


class StaticAlgorithm(Algorithm):
    def ask(self, max_candidates=None):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        return X if max_candidates is None else X[:max_candidates]

    def tell(self, evaluated):
        self.pop = evaluated


class CoreTests(unittest.TestCase):
    def problem(self):
        return Problem(8, xl=0, xu=1, n_ieq_constr=1,
                       objective=lambda X: -X.sum(axis=1),
                       inequalities=lambda X: X.sum(axis=1)-3)

    def test_batch_constraint_violation(self):
        p = Problem(2, xl=0, xu=2, n_ieq_constr=1, n_eq_constr=1,
                    objective=lambda X: X.sum(axis=1),
                    inequalities=lambda X: X[:, 0]-1,
                    equalities=lambda X: X[:, 1]-1,
                    equality_tolerance=0.1)
        e = Evaluator()
        pop = e.evaluate(p, [[1, 1], [2, 0]])
        np.testing.assert_allclose(pop.CV[:, 0], [0, 1.9])
        np.testing.assert_array_equal(pop.feasible, [True, False])
        self.assertEqual(e.n_eval, 2)
        self.assertEqual(pop.F.shape, (2, 1))

    def test_elementwise(self):
        p = ElementwiseProblem(2, 2, xl=0, xu=1,
                               objective=lambda x: [x.sum(), x[0]],
                               n_ieq_constr=1, inequalities=lambda x: x[0]-0.5)
        data = p.evaluate([[1, 0], [0, 1]], return_as_dictionary=True)
        np.testing.assert_array_equal(data["F"], [[1, 1], [1, 0]])
        self.assertEqual(data["G"].shape, (2, 1))

    def test_subclass(self):
        class Sphere(Problem):
            def _evaluate(self, X, out):
                out["F"] = (X**2).sum(axis=1)
        p = Sphere(2, xl=-2, xu=2)
        np.testing.assert_array_equal(p.evaluate([1, 2]), [[5]])

    def test_bad_shapes_and_bounds(self):
        p = self.problem()
        for x in ([[2]*8], [[0]*7], [[np.nan]*8], []):
            with self.assertRaises(ValueError):
                p.evaluate(x)
        with self.assertRaises(ValueError):
            Problem(2, xl=0, xu=1, objective=lambda X: [1, 2, 3]).evaluate([[0, 0]])

    def test_reproducibility_and_copy(self):
        p = self.problem()
        a = DemoBinaryGA(10)
        r1 = minimize(p, a, ("n_gen", 10), seed=9)
        r2 = minimize(p, a, ("n_gen", 10), seed=9)
        np.testing.assert_array_equal(r1.pop.X, r2.pop.X)
        self.assertFalse(hasattr(a, "pop"))
        self.assertEqual(r1.n_eval, 100)
        self.assertEqual(r1.n_gen, 10)
        self.assertEqual(r1.F[0, 0], -3)

    def test_budget_and_history(self):
        seen = []
        r = minimize(self.problem(), DemoBinaryGA(10), Termination(n_eval=23, n_gen=10),
                     seed=1, save_history=True, callback=lambda s: seen.append(s.n_eval))
        self.assertEqual(r.n_eval, 23)
        self.assertEqual(seen, [10, 20, 23])
        self.assertEqual([s.n_eval for s in r.history], seen)
        with self.assertRaises(ValueError):
            r.history[0].population.X[0, 0] = 3

    def test_small_budget(self):
        r = minimize(self.problem(), DemoBinaryGA(10), ("n_eval", 3), seed=1)
        self.assertEqual(r.n_eval, 3)
        self.assertEqual(len(r.pop), 3)

    def test_population_selection(self):
        p = Evaluator().evaluate(self.problem(), [[0]*8, [1]*8])
        self.assertEqual(len(p[0]), 1)
        self.assertEqual(len(Population.merge(p[:1], p[1:])), 2)
        np.testing.assert_array_equal(p.get("X"), p.X)

    def test_multiobjective_optimum(self):
        p = Problem(2, 2, xl=0, xu=1, objective=lambda X: np.column_stack((X[:, 0], 1-X[:, 0]+X[:, 1])))
        r = minimize(p, StaticAlgorithm(), ("n_gen", 1), seed=0)
        np.testing.assert_array_equal(r.F, [[0, 1], [1, 0]])

    def test_no_feasible_result(self):
        p = Problem(2, xl=0, xu=1, n_ieq_constr=1,
                    objective=lambda X: X.sum(axis=1), inequalities=lambda X: 2+X[:, 0])
        r = minimize(p, StaticAlgorithm(), ("n_gen", 1))
        self.assertIsNone(r.X)
        r = minimize(p, StaticAlgorithm(), ("n_gen", 1), return_least_infeasible=True)
        self.assertEqual(r.CV[0, 0], 2)
        self.assertFalse(r.opt.feasible[0])

    def test_invalid_termination(self):
        for v in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                Termination(n_eval=v)

    def test_empty_constraints(self):
        p = Problem(2, xl=0, xu=1, objective=lambda X: X.sum(axis=1))
        pop = Evaluator().evaluate(p, [[1, 1]])
        self.assertEqual(pop.G.shape, (1, 0))
        self.assertTrue(pop.feasible[0])


if __name__ == "__main__":
    unittest.main()
