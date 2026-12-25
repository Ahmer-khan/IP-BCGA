import unittest
import numpy as np
from ipbcga import (Problem, InnovationPathProblem, MinimumRadialProgress,
                    MinimumDecisionDistance, Termination)
from ipbcga.optimize import minimize
from ipbcga.core import Population, OperatorGA
from ipbcga.core.nondominated import nondominated_fronts
from ipbcga.ip.association import (radial_association, alpha_weights,
                                    priority_order, select_by_association, anchor_crowding)
from ipbcga.ip.survival import RankCrowdingAndAssociation, update_anchor_counts, current_anchor_index


def source_association(F, anchors, front, infeasible=None):
    """Exact common association logic from both supplied versions."""
    mat=np.zeros((len(front),len(anchors)))
    for i,ind in enumerate(front):
        p=F[ind if infeasible is None else infeasible[ind]]
        for j,a in enumerate(anchors):
            mat[i,j]=p[1]-F[a,1]
    association, crowding=np.zeros(len(front)),np.zeros(len(front))
    for i,row in enumerate(mat):
        pos=np.where(row>=0)[0]
        a=pos[np.argmin(row[pos])] if len(pos) else np.argmax(row)
        association[i],crowding[i]=a,row[a]
    return association,crowding


def pool(F,G=None,H=None):
    F=np.asarray(F,float)
    n=len(F)
    G=np.empty((n,0)) if G is None else np.asarray(G,float)
    H=np.empty((n,0)) if H is None else np.asarray(H,float)
    CV=np.maximum(G,0).sum(axis=1)+np.abs(H).sum(axis=1)
    return Population(np.arange(n)[:,None],F,G,H,CV[:,None],metadata={"F_ori":F[:,0:1]})


class AssociationTests(unittest.TestCase):
    def test_both_original_association_versions(self):
        rng=np.random.default_rng(8)
        for _ in range(30):
            F=rng.uniform(-2,2,(20,2))
            anchors=np.array([0,2,4,6,8])
            f=np.array([1,3,5,7])
            target=source_association(F,anchors,f)
            actual=radial_association(F,anchors,f)
            np.testing.assert_array_equal(actual[0],target[0])
            np.testing.assert_allclose(actual[1],target[1])
            infeas=np.array([10,15,19,17])
            target=source_association(F,anchors,np.array([0,2]),infeas)
            actual=radial_association(F,anchors,infeas[[0,2]])
            np.testing.assert_array_equal(actual[0],target[0])
            np.testing.assert_allclose(actual[1],target[1])

    def test_half_open_intervals_and_exact_anchor_boundaries(self):
        F=np.column_stack((np.arange(11), [.2,.5,.8,.1,.2,.3,.5,.6,.8,.9,1.]))
        a,c=radial_association(F,[0,1,2],np.arange(3,len(F)))
        np.testing.assert_array_equal(a,[0,0,0,1,1,2,2,2])
        np.testing.assert_allclose(c,[-.1,0,.1,0,.1,0,.1,.2],atol=1e-15)

    def test_ties_and_no_preceding_anchor(self):
        F=np.array([[0,.2],[0,.5],[0,.5],[0,.1],[0,.5],[0,.7]])
        a,c=radial_association(F,[0,1,2],[3,4,5])
        np.testing.assert_array_equal(a,[0,1,1])
        np.testing.assert_allclose(c,[-.1,0,.2])
        np.testing.assert_allclose(anchor_crowding(F,[0,1,2]),[0,.3,0])

    def test_weight_formula_and_priority_order(self):
        n,alpha=5,.15
        expected=np.array([2/((1+alpha)*n)*(1+x*(alpha-1)/(n-1)) for x in range(n)])
        np.testing.assert_allclose(alpha_weights(n,alpha),expected)
        self.assertEqual(priority_order(5,2),[2,3,4,1,0])
        np.testing.assert_array_equal(alpha_weights(1,alpha),[1])

    def test_split_roulette_never_duplicates_or_loses_groups(self):
        a=np.array([0,0,0,3,3,5,5,5,5,5])
        c=np.arange(len(a),dtype=float)
        for alpha in (.15,0,1):
            for seed in range(20):
                ids=select_by_association(a,c,9,7,2,alpha,np.random.default_rng(seed))
                self.assertEqual(len(ids),9)
                self.assertEqual(len(set(ids)),9)
                # All selected members of each group are highest-crowding members.
                for g in np.unique(a):
                    chosen=ids[a[ids]==g]
                    highest=np.flatnonzero(a==g)[::-1][:len(chosen)]
                    np.testing.assert_array_equal(chosen,highest)

    def test_counts_on_ordered_paths(self):
        old=np.array([[10,0],[9,.2],[8,.4],[7,.6]])
        path=old.copy()
        np.testing.assert_array_equal(update_anchor_counts(path,old,[4,3,1,0]),[5,4,2,0])
        path[2,0]-=.3
        np.testing.assert_array_equal(update_anchor_counts(path,old,[4,3,1,0]),[5,0,0,0])
        self.assertEqual(current_anchor_index([5,0,0,0]),1)


class SurvivalTests(unittest.TestCase):
    def test_nondominated_constraint_sort(self):
        C=np.array([[1,0],[0,1],[1,1],[2,2],[1,0]])
        fronts=nondominated_fronts(C)
        self.assertEqual([list(x) for x in fronts],[[0,1,4],[2],[3]])

    def test_unconstrained_anchor_first_and_radial_crowding(self):
        F=np.column_stack((np.linspace(1,.2,6),np.linspace(0,1,6)))
        p=pool(F)
        s=RankCrowdingAndAssociation(MinimumRadialProgress(.3))
        a=s.do(p,4,np.random.default_rng(2))
        self.assertEqual(len(a),4)
        np.testing.assert_array_equal(a.X[:3,0],[0,2,4])
        np.testing.assert_array_equal(a.get("is_anchor"),[1,1,1,0])
        np.testing.assert_array_equal(a.get("rank"),[0,0,0,1])
        np.testing.assert_allclose(a.get("crowding")[:3],[0,.4,.4])
        np.testing.assert_array_equal(a.get("association")[:3],[0,1,2])
        np.testing.assert_allclose(a.get("F_ori"),a.F[:,:1])
        # Reordered full pool: new global candidate indices do not break counts.
        b=s.do(p[[3,5,1,2,0,4]],4,np.random.default_rng(2),previous=a)
        np.testing.assert_array_equal(b.X[:3,0],[0,2,4])
        np.testing.assert_array_equal(b.get("counts")[:3],[1,1,0])

    def test_exact_boundary_association_with_and_without_base_constraints(self):
        # Anchors at 0, .5, 1; remaining candidates are dominated, including
        # a candidate at exactly .5 that must associate to anchor 1.
        F=np.array([[10,0],[8,.5],[6,1],[11,.25],[9,.5],[9,.75],[7,1.]])
        for G in (None, [[0],[0],[0],[1],[1],[1],[1]]):
            with self.subTest(constrained=G is not None):
                p=pool(F,G=G)
                for rule in (MinimumRadialProgress(.5), MinimumDecisionDistance(1)):
                    a=RankCrowdingAndAssociation(rule).do(p,len(p),np.random.default_rng(2))
                    by_row=np.argsort(a.X[:,0])
                    np.testing.assert_array_equal(a.get("is_anchor")[by_row],[1,1,1,0,0,0,0])
                    np.testing.assert_array_equal(a.get("association")[by_row],[0,1,2,0,1,1,2])
                    np.testing.assert_allclose(a.get("crowding")[by_row][3:],[.25,0,.25,0])

    def test_anchor_overflow_stays_within_capacity(self):
        F=np.column_stack((np.linspace(1,.2,6),np.linspace(0,1,6)))
        p=pool(F)
        s=RankCrowdingAndAssociation(MinimumRadialProgress(.01))
        a=s.do(p,2,np.random.default_rng(2))
        np.testing.assert_array_equal(a.X[:,0],[0,1])
        self.assertEqual(len(s.last_path),2)

    def test_constrained_prefers_all_feasible_and_uses_association_for_infeasible(self):
        F=np.array([[10,0],[9,.1],[8,.2],[7,.3],[6,.4],[5,.5],[4,.6]])
        p=pool(F,G=[[-1,0],[1,0],[-1,0],[0,1],[-1,0],[1,1],[2,2]])
        s=RankCrowdingAndAssociation(MinimumRadialProgress(.1))
        a=s.do(p,5,np.random.default_rng(9))
        np.testing.assert_array_equal(a.X[:3,0],[0,2,4])
        self.assertTrue(np.all(a.feasible[:3]))
        self.assertTrue(np.all(~a.feasible[3:]))
        self.assertTrue(np.all(a.get("rank")[3:]>0))
        np.testing.assert_array_equal(a.get("cv_rank")[3:],[0,0])
        global_ids=a.X[3:,0].astype(int)
        expected=source_association(F,np.array([0,2,4]),global_ids)
        np.testing.assert_array_equal(a.get("association")[3:],expected[0])
        np.testing.assert_allclose(a.get("crowding")[3:],expected[1])

    def test_all_infeasible_and_constraint_residual_priorities(self):
        p=pool([[1,0],[2,1],[3,.5]],G=[[1,0],[0,2],[3,3]])
        s=RankCrowdingAndAssociation(MinimumRadialProgress(.1))
        a=s.do(p,1,np.random.default_rng(4))
        self.assertEqual(a.X[0,0],0)
        self.assertFalse(a.get("is_anchor")[0])
        self.assertEqual(a.get("association")[0],-1)
        self.assertEqual(a.get("cv_rank")[0],0)
        self.assertEqual(a.get("counts")[0],-1)
        self.assertEqual(len(s.last_path),0)

    def test_all_constraint_combinations(self):
        F=[[5,0],[4,.2],[3,.4],[2,.6],[1,.8]]
        for g,h in ((True,False),(False,True),(True,True)):
            p=pool(F,G=[[0],[1],[0],[2],[0]] if g else None,
                   H=[[0],[1],[0],[2],[0]] if h else None)
            s=RankCrowdingAndAssociation(MinimumRadialProgress(.1))
            a=s.do(p,4,np.random.default_rng(9))
            np.testing.assert_array_equal(a.X[:,0],[0,2,4,1])

    def test_operator_ga_runs_with_survival_and_reproducibility(self):
        base=Problem(2,xl=0,xu=1,objective=lambda X: 3-X.sum(axis=1),
                     n_ieq_constr=1,inequalities=lambda X:X.sum(axis=1)-1.5)
        p=InnovationPathProblem(base,[0,0])
        def sample(problem,n,algorithm):
            X=algorithm.rng.random((n,problem.n_var))
            X[0]=problem.current[0]
            return X
        def select(problem,pop,n,algorithm):
            # Test stub isolates survival; actual selection tested separately.
            self.assertIn("association",pop.metadata)
            return algorithm.rng.integers(len(pop),size=(n,2))
        s=RankCrowdingAndAssociation(MinimumRadialProgress(.15))
        alg=OperatorGA(12,sampling=sample,selection=select,survival=s)
        a=minimize(p,alg,Termination(n_eval=41),seed=7,save_history=True)
        b=minimize(p,alg,Termination(n_eval=41),seed=7)
        self.assertEqual(a.n_eval,41)
        self.assertEqual(len(a.pop),12)
        np.testing.assert_array_equal(a.pop.X,b.pop.X)
        np.testing.assert_allclose(a.pop.get("F_ori"),3-a.pop.X.sum(axis=1)[:,None])
        self.assertGreater(len(a.algorithm.survival.last_path),0)


if __name__=="__main__":
    unittest.main()
