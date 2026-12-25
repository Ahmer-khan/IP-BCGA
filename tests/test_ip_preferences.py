import unittest
import numpy as np
from ipbcga.ip import IP_N_OBJ, validate_preferences


class PreferenceTests(unittest.TestCase):
    def test_single_objective_without_preferences(self):
        self.assertEqual(validate_preferences(1), (None, None))
        self.assertEqual(validate_preferences(1, [0], [1]), (None, None))

    def test_multiobjective_matching_base_dimensions(self):
        for m in [2, 3, 5]:
            z, w = validate_preferences(m, np.zeros(m), np.ones((1, m))/m)
            self.assertEqual(z.shape, (1, m))
            self.assertEqual(w.shape, (1, m))
            self.assertEqual(IP_N_OBJ, 2)

    def test_both_preferences_required(self):
        for z, w in [(None, [1, 1]), ([0, 0], None), (None, None)]:
            with self.assertRaises(ValueError):
                validate_preferences(2, z, w)

    def test_invalid_dimensions_or_values(self):
        for z, w in [([0], [1, 1]), ([[0], [0]], [1, 1]), ([0, 0], [1]),
                     ([0, float("nan")], [1, 1]), ([0, 0], [1, float("inf")])]:
            with self.assertRaises(ValueError):
                validate_preferences(2, z, w)
        with self.assertRaises(ValueError):
            validate_preferences(0)

    def test_copies_inputs(self):
        z = np.array([0., 0.])
        w = np.array([0.75, 0.25])
        out_z, out_w = validate_preferences(2, z, w)
        z[0], w[0] = 99, 99
        np.testing.assert_array_equal(out_z, [[0, 0]])
        np.testing.assert_array_equal(out_w, [[0.75, 0.25]])


if __name__ == "__main__":
    unittest.main()
