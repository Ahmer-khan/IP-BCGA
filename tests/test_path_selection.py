"""Targeted tests for anchor-first PathSelection and feasible-current invariant."""
import unittest
import numpy as np

from ipbcga import Problem, InnovationPathProblem, MinimumRadialProgress, Termination
from ipbcga.optimize import minimize
from ipbcga.core import Population, OperatorGA
from ipbcga.ip import PathSelection, RankCrowdingAndAssociation, alpha_weights
from ipbcga.ip.selection import _path_partner


def population(rank, association, crowding, counts, anchor_order, cv=None):
    n=len(rank)
    rank=np.array(rank,dtype=int)
    association=np.array(association,dtype=int)
    crowding=np.array(crowding,dtype=float)
    counts=np.array(counts,dtype=int)
    anchor_order=np.array(anchor_order,dtype=int)
    cv=np.zeros(n) if cv is None else np.asarray(cv,dtype=float)
    is_anchor=anchor_order>=0
    # Coordinates are consistent with path order, independently of row order.
    radial=np.maximum(association,0)+crowding
    radial[is_anchor]=anchor_order[is_anchor]
    F=np.column_stack((10-np.minimum(radial,9),radial))
    return Population(np.arange(n)[:,None],F,cv[:,None],np.empty((n,0)),cv[:,None],
                      metadata=dict(rank=rank,association=association,crowding=crowding,
                                    counts=counts,anchor_order=anchor_order,is_anchor=is_anchor))


def path_pop(counts=(5,1,0), legacy=False):
    # Row order purposefully differs from the path order: anchors at 3,4,1.
    p=population([1,0,1,0,0,2,1],[1,2,0,0,1,1,2],
                 [.05,1,.1,0,1,.3,.2],[-1,counts[2],-1,counts[0],counts[1],-1,-1],
                 [-1,2,-1,0,1,-1,-1])
    if legacy:
        assoc=p.get("association").copy()
        assoc[p.get("is_anchor")]=len(p)
        p=p.with_fields(association=assoc)
    return p


class ScriptedRNG:
    """Force a specific choice while checking arrays, sample sizes and weights."""
    def __init__(self, testcase, choices):
        self.testcase=testcase
        self.choices=iter(choices)

    def choice(self, available, size=None, replace=True, p=None):
        expected_available, expected_weights, answer=next(self.choices)
        np.testing.assert_array_equal(available,expected_available)
        if expected_weights is not None:
            np.testing.assert_allclose(p,expected_weights)
            self.testcase.assertIsNone(size)
            self.testcase.assertIn(answer,available)
        else:
            self.testcase.assertIsNone(p)
            self.testcase.assertFalse(replace)
            self.testcase.assertEqual(size,len(answer))
            self.testcase.assertEqual(len(set(answer)),len(answer))
            self.testcase.assertTrue(np.all(np.isin(answer,available)))
        return np.asarray(answer) if expected_weights is None else answer


class PartnerTests(unittest.TestCase):
    def test_rank_precedes_exact_association(self):
        rank=np.array([0,0,3,1,2,1])
        asso=np.array([0,1,1,2,2,0])
        crowd=np.array([0,.5,.12,.3,.5,.1])
        self.assertEqual(_path_partner(np.array([3,2,0,5]),1,rank,asso,crowd),0)

    def test_multiple_same_associations_min_scv_correct_index(self):
        rank=np.array([3,2,1,0,2,1,2,2])
        asso=np.array([0,1,2,3,1,0,1,2])
        scv=np.array([0,.01,.6,1,.35,.7,.2,.5])
        # Exact association (zero difference) is preferred to following
        # associations of the same rank, then minimize signed SCV.
        self.assertEqual(_path_partner(np.array([7,6,0,4,1]),1,rank,asso,scv),1)

    def test_no_matching_unique_best_rank(self):
        rank=np.array([2,1,3,2,2])
        asso=np.array([0,4,3,3,0])
        crowd=np.array([.1,.2,.4,.4,.2])
        self.assertEqual(_path_partner(np.array([4,2,1,3]),2,rank,asso,crowd),1)

    def test_rank_tie_excludes_worse_rank_and_picks_following_min_crowding(self):
        rank=np.array([1,1,2,1,3,1,1,1])
        asso=np.array([0,4,3,5,3,4,4,0])
        crowd=np.array([.15,.03,.1,.01,.001,.3,.12,.4])
        # Candidate 4/2 is closer in association but worse in rank.
        # Among rank-one following group 4, candidate 1 has smallest crowding.
        self.assertEqual(_path_partner(np.array([7,4,6,3,1,2,5]),2,rank,asso,crowd),1)

    def test_max_scv_over_all_preceding_min_rank_candidates(self):
        rank=np.array([1,1,2,1,2])
        asso=np.array([0,2,2,2,1])
        scv=np.array([.7,.4,.99,.1,.9])
        # Earlier association zero wins over nearer associations because its
        # SCV is largest among min-rank candidates, not all sampled ranks.
        self.assertEqual(_path_partner(np.array([4,3,2,1,0]),3,rank,asso,scv),0)

    def test_sampled_order_breaks_exact_scv_ties(self):
        rank=np.array([1,1,1])
        asso=np.array([1,1,1])
        scv=np.array([.2,.2,.3])
        self.assertEqual(_path_partner(np.array([1,0,2]),1,rank,asso,scv),1)
        self.assertEqual(_path_partner(np.array([1,0]),2,rank,asso,scv),1)

class SelectionTests(unittest.TestCase):
    def test_anchor_order_and_priority_and_tournament_excludes_first(self):
        p=path_pop()
        selector=PathSelection(.15,pressure=5)
        rng=ScriptedRNG(self,[
            ([4,1,3],alpha_weights(3,.15),4),
            ([0,1,2,3,5,6],None,[1,0,3,5,2]),
        ])
        np.testing.assert_array_equal(selector.do(p,1,rng),[[4,1]])
        # Reordering all population rows retains ordinal-based association.
        permutation=np.array([5,4,6,3,0,1,2])
        inverse=np.argsort(permutation)
        rng=ScriptedRNG(self,[
            (inverse[[4,1,3]],alpha_weights(3,.15),inverse[4]),
            (np.delete(np.arange(7),inverse[4]),None,inverse[[1,0,3,5,2]]),
        ])
        np.testing.assert_array_equal(selector.do(p[permutation],1,rng),[inverse[[4,1]]])

    def test_last_current_anchor_uniform_without_permanent_alpha_change(self):
        selector=PathSelection(.15,pressure=2)
        rng=ScriptedRNG(self,[
            ([1,4,3],[1/3]*3,1),
            ([0,2,3,4,5,6],None,[6,0]),
        ])
        np.testing.assert_array_equal(selector.do(path_pop(counts=(5,5,0)),1,rng),[[1,6]])
        self.assertEqual(selector.alpha,.15)
        rng=ScriptedRNG(self,[
            ([4,1,3],alpha_weights(3,.15),4),
            ([0,1,2,3,5,6],None,[0,5]),
        ])
        np.testing.assert_array_equal(selector.do(path_pop(),1,rng),[[4,0]])

    def test_legacy_sentinel_locally_uses_anchor_self_association(self):
        p=path_pop(legacy=True)
        selector=PathSelection(.15,pressure=2)
        rng=ScriptedRNG(self,[
            ([4,1,3],alpha_weights(3,.15),4),
            ([0,1,2,3,5,6],None,[3,1]),
        ])
        np.testing.assert_array_equal(selector.do(p,1,rng),[[4,1]])
        np.testing.assert_array_equal(p.get("association")[[3,4,1]],[7,7,7])

    def test_seeded_pairs_and_large_pressure(self):
        selector=PathSelection(.15,pressure=30)
        p=path_pop()
        result=selector.do(p,100,np.random.default_rng(8))
        self.assertEqual(result.shape,(100,2))
        np.testing.assert_array_equal(result,selector.do(p,100,np.random.default_rng(8)))
        self.assertTrue(np.all(p.get("is_anchor")[result[:,0]]))
        self.assertTrue(np.all(result[:,0]!=result[:,1]))
        # The full tournament contains rank-zero anchors; rank wins.
        self.assertTrue(np.all(p.get("rank")[result[:,1]] == 0))
        # For the last anchor, all remaining rank-zero anchors precede it
        # and their self-association SCVs are zero (sample order decides).
        self.assertTrue(all((a==1 and b in (3,4)) or
                            (a==3 and b==4) or (a==4 and b==1)
                            for a,b in result))

    def test_single_anchor_and_singleton(self):
        p=population([1,0,2],[0,0,0],[.2,0,.4],[-1,0,-1],[-1,0,-1])
        r=PathSelection().do(p,12,np.random.default_rng(2))
        np.testing.assert_array_equal(r,np.tile([1,0],(12,1)))
        lone=population([0],[0],[0],[0],[0])
        np.testing.assert_array_equal(PathSelection().do(lone,3,np.random.default_rng(2)),
                                      np.zeros((3,2),dtype=int))
        infeasible=population([1],[-1],[0],[-1],[-1],cv=[1.])
        with self.assertRaisesRegex(ValueError,"feasible current-solution anchor"):
            PathSelection().do(infeasible,2,np.random.default_rng(2))

    def test_worse_rank_infeasible_candidate_cannot_override_rank(self):
        p=path_pop()
        cv=np.zeros(len(p))
        cv[5]=1
        p=Population(p.X,p.F,cv[:,None],p.H,cv[:,None],metadata=p.metadata)
        rng=ScriptedRNG(self,[
            ([4,1,3],alpha_weights(3,.15),4),
            ([0,1,2,3,5,6],None,[1,0,3,5,2]),
        ])
        np.testing.assert_array_equal(PathSelection().do(p,1,rng),[[4,1]])

    def test_association_scv_is_derived_from_own_anchor_not_legacy_crowding(self):
        p=population([0,0,1,1,1],[0,1,0,0,1],
                     [0,1,.1,.7,.2],[0,0,-1,-1,-1],[0,1,-1,-1,-1])
        # Perturb the legacy crowding values without changing F; selection
        # derives the signed radial SCV directly.
        p=p.with_fields(crowding=np.array([0.,1.,8.,.001,0.]))
        rng=ScriptedRNG(self,[([0,1],alpha_weights(2,.15),0),
                              ([1,2,3,4],None,[3,4,2])])
        np.testing.assert_array_equal(PathSelection(pressure=3).do(p,1,rng),[[0,2]])

    def test_no_feasible_anchor_is_not_valid_ip_selection(self):
        p=population([2,1,1,3],[-1]*4,[0]*4,[-1]*4,[-1]*4,
                     cv=[.1,1.,2.,.05])
        with self.assertRaisesRegex(ValueError,"feasible current-solution anchor"):
            PathSelection(pressure=3).do(p,1,np.random.default_rng(1))

    def test_validation_and_empty_request(self):
        p=path_pop()
        self.assertEqual(PathSelection().do(p[:0],0,np.random.default_rng(4)).shape,(0,2))
        for kwargs in ({"alpha":-1},{"alpha":np.nan},{"pressure":0},
                       {"pressure":1.5},{"stable_generations":False}):
            with self.assertRaises(ValueError):
                PathSelection(**kwargs)
        for bad in (-1,1.5,True):
            with self.assertRaises(ValueError):
                PathSelection().do(p,bad,np.random.default_rng(4))
        with self.assertRaisesRegex(ValueError,"nonempty"):
            PathSelection().do(p[:0],1,np.random.default_rng(4))
        with self.assertRaisesRegex(ValueError,"requires survival"):
            PathSelection().do(Population(p.X,p.F,p.G,p.H,p.CV),1,np.random.default_rng(4))
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            PathSelection().do(p.with_fields(anchor_order=np.zeros(len(p),dtype=int)),1,np.random.default_rng(4))


def sample(problem,n,algorithm):
    """Test fixture only; research PathSampling has not been provided."""
    if problem.variable_type=="binary":
        X=algorithm.rng.integers(0,2,size=(n,problem.n_var))
    else:
        X=algorithm.rng.random((n,problem.n_var))
    X[0]=problem.current[0]
    return X


class IntegrationTests(unittest.TestCase):
    def test_selection_and_survival_retain_current_in_continuous_and_binary_runs(self):
        for kind in ("continuous","binary"):
            with self.subTest(kind=kind):
                base=Problem(6,xl=0,xu=1,variable_type=kind,
                             objective=lambda X:8-X.sum(axis=1),
                             n_ieq_constr=1,inequalities=lambda X:X.sum(axis=1)-3)
                p=InnovationPathProblem(base,np.zeros(6))
                selector=PathSelection(.15)
                alg=OperatorGA(12,n_offsprings=7,sampling=sample,selection=selector,
                               survival=RankCrowdingAndAssociation(MinimumRadialProgress(.15)))
                r=minimize(p,alg,Termination(n_eval=41),seed=17,save_history=True)
                repeat=minimize(p,alg,Termination(n_eval=41),seed=17)
                self.assertEqual(r.n_eval,41)
                np.testing.assert_array_equal(r.pop.X,repeat.pop.X)
                self.assertIsInstance(r.algorithm.selection,PathSelection)
                for state in r.history:
                    pop=state.population
                    p.validate(pop.X)
                    first=pop.get("anchor_order")==0
                    self.assertEqual(first.sum(),1)
                    self.assertTrue(np.all(pop.get("is_anchor")[first]))
                    self.assertTrue(np.all(pop.feasible[first]))
                    np.testing.assert_array_equal(pop.X[first],p.current)
                    np.testing.assert_array_equal(pop.F[first,1],[0])

    def test_infeasible_current_rejected_even_if_other_candidates_are_feasible(self):
        for kind in ("continuous","binary"):
            base=Problem(6,xl=0,xu=1,variable_type=kind,
                         objective=lambda X:8-X.sum(axis=1),
                         n_ieq_constr=1,inequalities=lambda X:X.sum(axis=1)-3)
            p=InnovationPathProblem(base,np.ones(6))
            alg=OperatorGA(12,sampling=sample,selection=PathSelection(),
                           survival=RankCrowdingAndAssociation(MinimumRadialProgress(.15)))
            with self.assertRaisesRegex(ValueError,"current solution must be feasible"):
                minimize(p,alg,Termination(n_eval=12),seed=17)

    def test_current_is_required_in_initialized_population(self):
        p=InnovationPathProblem(Problem(4,xl=0,xu=1,objective=lambda X:5-X.sum(axis=1)),
                                np.zeros(4))
        alg=OperatorGA(10,sampling=lambda p,n,a:np.ones((n,p.n_var)),
                       selection=PathSelection(),
                       survival=RankCrowdingAndAssociation(MinimumRadialProgress(.1)))
        with self.assertRaisesRegex(ValueError,"must include the current solution"):
            minimize(p,alg,Termination(n_gen=1),seed=17)

    def test_current_feasibility_check_uses_existing_evaluation_and_budget(self):
        calls=[]
        def objective(X):
            calls.append(X.copy())
            return 5-X.sum(axis=1)
        base=Problem(4,xl=0,xu=1,objective=objective,
                     n_eq_constr=1,equalities=lambda X:X[:,0]-5e-7,
                     equality_tolerance=1e-6)
        p=InnovationPathProblem(base,np.zeros(4))
        alg=OperatorGA(12,sampling=sample,selection=PathSelection(),
                       survival=RankCrowdingAndAssociation(MinimumRadialProgress(.15)))
        r=minimize(p,alg,Termination(n_eval=1),seed=17)
        self.assertEqual(r.n_eval,1)
        self.assertEqual(len(calls),1)
        np.testing.assert_array_equal(calls[0],p.current)
        self.assertTrue(r.pop.feasible[0])
        self.assertTrue(r.pop.get("is_anchor")[0])


if __name__=="__main__":
    unittest.main()
