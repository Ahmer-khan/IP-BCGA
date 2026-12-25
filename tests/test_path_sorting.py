import unittest
import numpy as np
from ipbcga.ip import (
    PathSorting, StepConstraints, MinimumRadialProgress, MinimumDecisionDistance,
    perpendicular_distance, rank_from_fronts,
)


def original_path_fronts(F, step):
    """Ranking loop from the supplied PathSorting, for G1 and nonzero performance."""
    first_ind = F[:, 0].argsort()
    temp = F[first_ind]
    non_ind = temp[:, -1].argsort()
    dom_mat = np.zeros((F.shape[0], F.shape[0]))
    nex_can = 0
    for i in range(len(F)):
        step_check = i == nex_can
        if step_check:
            mini = np.inf
            dom_mat[i, :] = 0
        for j in range(i+1, len(F)):
            a, p = temp[non_ind[i]], temp[non_ind[j]]
            if p[1] >= a[1] and a[0] < p[0]:
                dom_mat[j, i] = 1
            elif p[1] > a[1] and a[0] <= p[0]:
                dom_mat[j, i] = 1
            elif step_check:
                del1, del2 = p[1]-a[1], a[0]-p[0]
                point_mat = np.array([-del2/a[0], del1/step])
                if del1 < step:
                    dom_mat[j, i] = 1
                else:
                    direction = np.array([-1, 1])
                    unit = direction / np.linalg.norm(direction)
                    vio = np.linalg.norm(point_mat-np.dot(point_mat, unit)*unit)
                    if vio < mini:
                        if mini != np.inf:
                            for k in range(nex_can, j):
                                dom_mat[k, i] = 1
                        mini = vio
                        nex_can = j
    fronts = []
    while True:
        front = np.where(np.sum(dom_mat, axis=1, keepdims=True) == 0)[0]
        if not len(front):
            break
        fronts.append(np.array([first_ind[non_ind[i]] for i in front]))
        for ele in front:
            dom_mat[:, ele] = 0
            dom_mat[ele, :] = 2
    return fronts


class ExactMoveCount:
    def __init__(self, delta):
        self.delta = delta

    def calculate(self, x_a, f_a, x_p, f_p):
        diff = np.count_nonzero(x_p > x_a)
        cv = self.delta-diff
        return cv, abs(cv), diff


class StepTests(unittest.TestCase):
    def test_g1_and_g2_distinct(self):
        xa, xp = np.array([0, 0]), np.array([3, 4])
        fa, fp = np.array([10, 1]), np.array([8, 1.2])
        g1, g2 = StepConstraints(MinimumRadialProgress(.3)), StepConstraints(MinimumDecisionDistance(4))
        self.assertFalse(g1.evaluate(xa, fa, xp, fp).feasible)
        self.assertTrue(g2.evaluate(xa, fa, xp, fp).feasible)
        self.assertAlmostEqual(g2.coordinate(g2.evaluate(xa, fa, xp, fp)), 1.25)

    def test_equality_violation_both_sides(self):
        rule = StepConstraints(ExactMoveCount(2))
        a = np.zeros(3)
        f = np.array([1, 0])
        for p, expected in [([1,0,0], (1,1,False)), ([1,1,0], (0,0,True)), ([1,1,1], (-1,1,False))]:
            ev = rule.evaluate(a, f, np.array(p), f)
            self.assertEqual((ev.residuals[0], ev.violations[0], ev.feasible), expected)

    def test_multiple_rules_require_explicit_direction_and_all_feasible(self):
        rules = [MinimumRadialProgress(.1), ExactMoveCount(2)]
        with self.assertRaises(ValueError):
            StepConstraints(rules)
        s = StepConstraints(rules, directed_index=0)
        ev = s.evaluate(np.zeros(3), [1,0], np.array([1,0,0]), [.5,.2])
        self.assertAlmostEqual(s.coordinate(ev), 2)
        self.assertFalse(ev.feasible)
        self.assertEqual(ev.violations, (0.0, 1.0))

    def test_custom_direction_and_scale(self):
        class Custom:
            def calculate(self, *args):
                return -2., 0., 5.
        with self.assertRaises(ValueError):
            StepConstraints(Custom())
        s = StepConstraints(Custom(), directed_scale=10)
        ev = s.evaluate(None,None,None,None)
        self.assertEqual(s.coordinate(ev), .5)
        s = StepConstraints([Custom(), Custom()], directed_coordinate=lambda e: e.metrics[0]/10)
        self.assertEqual(s.coordinate(s.evaluate(None,None,None,None)), .5)

    def test_invalid_constraint_and_direction(self):
        class Bad:
            delta = 1
            def calculate(self, *args):
                return 0, -1, 1
        with self.assertRaises(ValueError):
            StepConstraints(Bad()).evaluate(None,None,None,None)
        with self.assertRaises(ValueError):
            perpendicular_distance([1, 0],[0, 0])
        self.assertAlmostEqual(perpendicular_distance([-2, 2], [-1, 1]), 0)
        self.assertAlmostEqual(perpendicular_distance([1, 1], [-1, 1]), np.sqrt(2))


class PathSortingTests(unittest.TestCase):
    def test_g1_parity_against_original(self):
        rng=np.random.default_rng(12)
        for step in (.05,.2,.6):
            for _ in range(25):
                X=rng.random((17,4))
                F=np.column_stack((rng.uniform(.1,5,17), rng.uniform(0,2,17)))
                actual=PathSorting(MinimumRadialProgress(step)).do(X,F)
                expected=original_path_fronts(F,step)
                self.assertEqual(len(actual.fronts),len(expected))
                for a,b in zip(actual.fronts,expected):
                    np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(actual.rank,rank_from_fronts(expected, len(F)))

    def test_fronts_and_path_diagnostics(self):
        X=np.arange(6)[:,None]
        F=np.column_stack((np.linspace(1,.2,6),np.linspace(0,1,6)))
        result=PathSorting(MinimumRadialProgress(.3)).do(X,F)
        np.testing.assert_array_equal(result.path_indices,[0,2,4])
        np.testing.assert_array_equal(result.rank,[0,1,0,1,0,1])
        np.testing.assert_allclose(result.step_residuals.ravel(), [0,-.1,-.1])
        np.testing.assert_array_equal(result.step_violations.ravel(), [0,0,0])
        self.assertEqual(result.counts, (0,0,0))
        self.assertFalse(result.fronts[0].flags.writeable)

    def test_cd_only_for_counts(self):
        X=np.arange(6)[:,None]
        F=np.column_stack((np.linspace(1,.2,6),np.linspace(0,1,6)))
        Cd=F+10
        r=PathSorting(MinimumRadialProgress(.3)).do(X,F,Cd=Cd,prev_anch=Cd,counts=[5,6,7])
        self.assertEqual(r.counts,(6,7,7))
        np.testing.assert_allclose(r.step_residuals.ravel(),[0,-.1,-.1])

    def test_zero_anchor_requires_explicit_scale_only_if_division_is_needed(self):
        X=np.array([[0],[1],[2]])
        F=np.array([[0,0],[-1,1],[-2,2]], dtype=float)
        with self.assertRaisesRegex(ValueError, "nonzero anchor performance"):
            PathSorting(MinimumRadialProgress(.5)).do(X,F)
        r=PathSorting(MinimumRadialProgress(.5), performance_scale=2).do(X,F)
        self.assertEqual(len(r.rank),3)
        # A zero-performance terminal anchor is legitimate; it does not
        # require an alternative denominator if no directed comparison uses it.
        r=PathSorting(MinimumRadialProgress(.5)).do(X,[[2,0],[1,1],[0,2]])
        np.testing.assert_array_equal(r.path_indices,[0,1,2])

    def test_empty(self):
        empty=PathSorting(MinimumRadialProgress(.5)).do(np.empty((0,1)),np.empty((0,2)))
        self.assertEqual(len(empty.fronts),0)
        self.assertEqual(empty.step_violations.shape,(0,1))

    def test_g2_changes_ranking(self):
        X=np.array([[0],[.05],[.6],[.8]])
        F=np.array([[10,0],[9,.2],[8,.4],[7,.6]])
        a=PathSorting(MinimumRadialProgress(.15)).do(X,F)
        b=PathSorting(MinimumDecisionDistance(.3)).do(X,F)
        self.assertIn(1,a.path_indices)
        self.assertNotIn(1,b.path_indices)


if __name__=="__main__":
    unittest.main()
