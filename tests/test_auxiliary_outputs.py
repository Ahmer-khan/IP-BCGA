import unittest
import numpy as np
from ipbcga import Problem, ElementwiseProblem
from ipbcga.core import Evaluator


class AuxiliaryTests(unittest.TestCase):
    def test_generic_declared_extra_fields(self):
        class Base(Problem):
            def _evaluate(self, X, out):
                out["F"] = X[:, 0]
                out["measurement"] = X
        p = Base(2, xl=0, xu=1, extra_outputs={"measurement": 2})
        X = [[0, 1], [1, 0]]
        self.assertEqual(p.evaluate(X).shape, (2, 1))
        np.testing.assert_array_equal(p.evaluate(X, return_as_dictionary=True)["measurement"], X)
        np.testing.assert_array_equal(Evaluator().evaluate(p, X).get("measurement"), X)

    def test_elementwise_auxiliary_fields(self):
        class Base(ElementwiseProblem):
            def _evaluate_one(self, x, out):
                out["F"] = x[0]
                out["measurement"] = x
        p = Base(2, xl=0, xu=1, extra_outputs={"measurement": 2})
        np.testing.assert_array_equal(p.evaluate([[0, 1], [1, 0]], "measurement"), [[0, 1], [1, 0]])

    def test_auxiliary_output_validation(self):
        with self.assertRaises(ValueError):
            Problem(2, xl=0, xu=1, extra_outputs={"F": 1})
        with self.assertRaises(ValueError):
            Problem(2, xl=0, xu=1, extra_outputs={"measurement": 0})
        p = Problem(2, xl=0, xu=1, objective=lambda X: X[:, 0], extra_outputs={"measurement": 2})
        with self.assertRaises(ValueError):
            p.evaluate([[0, 1]])


if __name__ == "__main__":
    unittest.main()
