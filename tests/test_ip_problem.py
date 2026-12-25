import unittest
import numpy as np
from ipbcga import Problem, ElementwiseProblem, InnovationPathProblem
from ipbcga.optimize import minimize
from ipbcga.core import Evaluator, Population
from ipbcga.ip import asf, AspirationNormalizer, BoundsNormalizer, distance_from_current
from examples.engine_smoke_test import DemoBinaryGA


class IPProblemTests(unittest.TestCase):
    def test_zero_current_gap_uses_initial_batch_reference(self):
        base = Problem(8, 2, xl=0, xu=1,
                       objective=lambda X: np.column_stack((X[:, 0], X[:, 1:].sum(axis=1))))
        curr = np.zeros((1, 8))
        z = np.array([[0., 0.]])
        w = np.array([[.75, .25]])
        X = np.random.default_rng(1).random((42, 8))
        F = base.evaluate(X)
        scale = np.max(np.abs(F-z), axis=0, keepdims=True)
        expected_f = np.max(((F-z)/scale)/w, axis=1)
        expected_d = [np.linalg.norm(curr[0]-x.T) for x in X]
        p = InnovationPathProblem(base, curr, z=z, w=w)
        np.testing.assert_allclose(p.evaluate(X), np.column_stack((expected_f, expected_d)))
        np.testing.assert_allclose(p.objective_scales, scale)
        np.testing.assert_array_equal(p.normalized_aspiration, [[0,0]])
        self.assertEqual(p.n_var, 8)
        self.assertEqual(p.n_obj, 2)
        np.testing.assert_allclose(p.current_objectives(), [[0, 0]])

    def test_nonzero_zdt1_current_asf_and_fixed_origin_difference(self):
        def zdt1(X):
            f1 = X[:, 0]
            g = 1 + 9 * X[:, 1:].mean(axis=1)
            return np.column_stack((f1, g * (1 - np.sqrt(f1 / g))))

        base = Problem(8, 2, xl=0, xu=1, objective=zdt1)
        curr = np.zeros((1, 8))
        curr[0, :4] = [.5, .51, .002, .001]
        X = np.vstack((curr, np.zeros((1, 8)),
                       [[.5, .41, .002, .001, 0, 0, 0, 0]]))
        p = InnovationPathProblem(base, curr, z=[[0, 0]], w=[[.5, .5]])
        evaluated = p.evaluate(X, ["F", "F_ori"], return_as_dictionary=True)
        F_ori = zdt1(X)
        expected_asf = np.max((F_ori / F_ori[0]) / .5, axis=1)
        expected_difference = np.linalg.norm(X - curr, axis=1)
        np.testing.assert_allclose(evaluated["F_ori"], F_ori)
        np.testing.assert_allclose(evaluated["F"][:, 0], expected_asf)
        np.testing.assert_allclose(evaluated["F"][:, 1], expected_difference)
        np.testing.assert_allclose(evaluated["F"][0], [2., 0])
        self.assertAlmostEqual(evaluated["F"][-1, 1], .1)

    def test_single_objective_direct_performance(self):
        base = Problem(2, xl=0, xu=10, objective=lambda X: -X.sum(axis=1))
        p = InnovationPathProblem(base, [1, 2])
        F = p.evaluate([[1, 2], [4, 6], [0, 2]])
        np.testing.assert_allclose(F, [[-3, 0], [-10, 0.5], [-2, 0.1]])
        self.assertEqual(p.n_base_obj, 1)
        self.assertEqual(p.n_obj, 2)
        self.assertIsNone(p.w)
        self.assertIsNone(p.objective_scales)
        self.assertIsNone(p.normalized_aspiration)

    def test_more_than_two_objectives_and_no_weight_normalization(self):
        base = Problem(2, 3, xl=0, xu=10, objective=lambda X: np.column_stack((X, X.sum(axis=1))))
        p = InnovationPathProblem(base, [1, 1], z=[1, 2, 3], w=[2, 4, 8])
        np.testing.assert_allclose(p.evaluate([[3, 2]]), [[.5, np.sqrt(5)/10]])
        self.assertEqual(p.n_base_obj, 3)
        self.assertEqual(p.n_obj, 2)

    def test_nonzero_original_aspiration_and_objective_unit_invariance(self):
        # Two equivalent applications, with very different objective units.
        X=np.array([[.5,.5],[.3,.4],[.2,.6]])
        z=np.array([100., .01])
        base=Problem(2,2,xl=0,xu=1,
                     objective=lambda X:z+X*np.array([2000.,.04]))
        p=InnovationPathProblem(base,X[0],z=z,w=[.5,.5])
        actual=p.evaluate(X)
        np.testing.assert_allclose(p.objective_scales,[[1000.,.02]])
        np.testing.assert_allclose(p.objective_normalizer.transform(z),[[0,0]])
        np.testing.assert_allclose(p.objective_normalizer.transform(base.evaluate(X[0])),[[1,1]])
        np.testing.assert_allclose(actual[:,0],[2.,1.6,2.4])
        unit=np.array([.001,1e6])
        other=Problem(2,2,xl=0,xu=1,objective=lambda X:base.evaluate(X)*unit)
        equivalent=InnovationPathProblem(other,X[0],z=z*unit,w=[.5,.5])
        np.testing.assert_allclose(equivalent.evaluate(X),actual)

    def test_mixed_zero_scale_fallback_is_frozen_and_no_clipping(self):
        base=Problem(2,2,xl=0,xu=10,objective=lambda X:X+np.array([2,5]))
        p=InnovationPathProblem(base,[0,1],z=[2,5],w=[.5,.5])
        a=p.evaluate([[0,1],[2,3]])
        np.testing.assert_allclose(p.objective_scales,[[2,1]])
        np.testing.assert_allclose(a[:,0],[2,6])
        np.testing.assert_allclose(p.evaluate([[8,2]])[:,0],[8])
        np.testing.assert_allclose(p.objective_scales,[[2,1]])

    def test_no_observed_gap_warns_and_uses_one_unit(self):
        with self.assertWarnsRegex(RuntimeWarning,"one original objective unit"):
            n=AspirationNormalizer([[3,6]],[[3,7]],[[3,7],[3,8]])
        np.testing.assert_array_equal(n.scale,[[1,1]])
        np.testing.assert_allclose(n.transform([[2,9]]),[[-1,3]])

    def test_asf_strictly_lower_aspiration_and_attainment(self):
        w=[.75,.25]
        F=[[2,3],[0,1],[0,0]]
        self.assertTrue(np.all(asf(F,[-1,-1],w)>0))
        np.testing.assert_allclose(asf(F,[0,0],w),[12,4,0])

    def test_asf_preserves_negative_values(self):
        np.testing.assert_allclose(asf([[2, 3]], [6, 9], [2, 2]), [-2])

    def test_original_distance_is_normalized(self):
        base = Problem(2, xl=[0, 0], xu=[1000, 1], objective=lambda X: X[:, 0])
        p = InnovationPathProblem(base, [0, 0])
        np.testing.assert_allclose(p.evaluate([[500, 1]])[:, 1], [np.sqrt(1.25)])
        np.testing.assert_allclose(distance_from_current([1, 1], [[4, 5]], BoundsNormalizer([0, 0], [10, 10])), [.5])

    def test_preserves_constraints_and_one_base_evaluation_per_batch(self):
        class Base(Problem):
            def __init__(self):
                super().__init__(n_var=2, n_obj=2, xl=0, xu=2,
                                 n_ieq_constr=1, n_eq_constr=1, equality_tolerance=0.1)
                self.calls = []
            def _evaluate(self, X, out):
                self.calls.append(len(X))
                out["F"] = X
                out["G"] = X[:, 0]-1
                out["H"] = X[:, 1]-1
        base = Base()
        p = InnovationPathProblem(base, [1, 1], z=[0, 0], w=[1, 1])
        self.assertEqual(base.calls, [])
        e = Evaluator()
        pop = e.evaluate(p, [[1, 1], [2, 0]])
        self.assertEqual(base.calls, [2])
        self.assertEqual(e.n_eval, 2)
        np.testing.assert_allclose(pop.G, [[0], [1]])
        np.testing.assert_allclose(pop.H, [[0], [-1]])
        np.testing.assert_allclose(pop.CV, [[0], [1.9]])
        np.testing.assert_array_equal(pop.feasible, [True, False])
        self.assertEqual(p.equality_tolerance, base.equality_tolerance)
        self.assertEqual(p.n_constr, 2)
        np.testing.assert_array_equal(pop.get("F_ori"), [[1, 1], [2, 0]])

    def test_elementwise_problem(self):
        base = ElementwiseProblem(2, 2, xl=0, xu=1, objective=lambda x: [x[0], x[1]])
        p = InnovationPathProblem(base, [0, 0], z=[0, 0], w=[1, 1])
        with self.assertWarnsRegex(RuntimeWarning,"one original objective unit"):
            np.testing.assert_allclose(p.evaluate([0, 1]), [[1, 1]])

    def test_validation(self):
        base = Problem(2, 2, xl=0, xu=1, objective=lambda X: X)
        for curr in ([[0, 0], [1, 1]], [2, 0], [0]):
            with self.assertRaises(ValueError):
                InnovationPathProblem(base, curr, z=[0, 0], w=[1, 1])
        for z, w in [(None, None), ([0], [1, 1]), ([0, 0], [0, 1]), ([0, 0], [-1, 1])]:
            with self.assertRaises(ValueError):
                InnovationPathProblem(base, [0, 0], z=z, w=w)

    def test_integration_with_engine(self):
        base = Problem(8, xl=0, xu=1, objective=lambda X: -X.sum(axis=1))
        p = InnovationPathProblem(base, np.zeros(8))
        result = minimize(p, DemoBinaryGA(10), ("n_eval", 22), seed=1, save_history=True)
        self.assertEqual(result.n_eval, 22)
        self.assertEqual(result.pop.F.shape, (10, 2))
        np.testing.assert_allclose(result.pop.F[:, 0], -result.pop.X.sum(axis=1))
        np.testing.assert_allclose(result.F_ori, -result.X.sum(axis=1)[:, None])
        for state in result.history:
            np.testing.assert_allclose(state.population.get("F_ori"), -state.population.X.sum(axis=1)[:, None])

    def test_all_constraint_combinations(self):
        X = [[.2, .8], [.8, .2]]
        for ng, nh in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            with self.subTest(ng=ng, nh=nh):
                base = Problem(2, 2, xl=0, xu=1, objective=lambda X: X,
                               n_ieq_constr=ng, n_eq_constr=nh,
                               inequalities=lambda X: X[:, 0]-.5,
                               equalities=lambda X: X[:, 1]-.5)
                p = InnovationPathProblem(base, [0, 0], z=[0, 0], w=[1, 1])
                d = p.evaluate(X, return_as_dictionary=True)
                expected = base.evaluate(X, ["F", "G", "H"], return_as_dictionary=True)
                np.testing.assert_array_equal(d["F_ori"], expected["F"])
                self.assertEqual(p.n_constr, ng+nh)
                for k, n in [("G", ng), ("H", nh)]:
                    self.assertEqual(k in d, n > 0)
                    if n:
                        np.testing.assert_array_equal(d[k], expected[k])

    def test_normalization_nonzero_lower_bounds_and_fixed_variable(self):
        base = Problem(3, xl=[-5, 2, 7], xu=[5, 6, 7], objective=lambda X: X[:, 0])
        p = InnovationPathProblem(base, [0, 3, 7])
        np.testing.assert_allclose(p.normalizer.transform([[5, 6, 7]]), [[1, 1, 0]])
        np.testing.assert_allclose(p.evaluate([[5, 5, 7]]), [[5, np.sqrt(.5)]])
        np.testing.assert_allclose(p.current_objectives(), [[0, 0]])

    def test_F_ori_in_multiple_objective_population(self):
        base = Problem(2, 3, xl=0, xu=10,
                       objective=lambda X: np.column_stack((X, X.sum(axis=1))))
        p = InnovationPathProblem(base, [0, 0], z=[0, 0, 0], w=[1, 2, 3])
        e = Evaluator()
        a = e.evaluate(p, [[1, 2], [3, 4]])
        b = e.evaluate(p, [[5, 6]])
        merged = Population.merge(a, b)[[2, 0]]
        np.testing.assert_array_equal(merged.get("F_ori"), [[5, 6, 11], [1, 2, 3]])
        np.testing.assert_array_equal(p.evaluate([[1, 2]], return_values_of="F_ori"), [[1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
