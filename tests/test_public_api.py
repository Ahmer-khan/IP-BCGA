"""End-to-end tests of the fixed, standalone IP-BCGA user interface."""
import io
import unittest
import numpy as np

from ipbcga import (Problem, ElementwiseProblem, InnovationPathProblem, minimize,
                    Termination, MinimumRadialProgress, MinimumDecisionDistance,
                    StepConstraints, PathResult, TwoPointCrossover, SwapMutation)
from ipbcga.algorithms import IPBCGA
from ipbcga.ip import PathSampling, PathSelection, RankCrowdingAndAssociation, ordered_path


class SamplingTests(unittest.TestCase):
    def test_continuous_matches_supplied_sampling_formula(self):
        p=InnovationPathProblem(
            Problem(3,xl=[-3,2,5],xu=[4,8,5],objective=lambda X:X.sum(axis=1)),
            [-1,4,5])
        rng=np.random.default_rng(10)
        X=PathSampling().do(p,8,rng)
        original=p.xl+(p.xu-p.xl)*np.random.default_rng(10).random((8,3))
        original[0]=p.current[0]
        np.testing.assert_array_equal(X,original)
        np.testing.assert_array_equal(X,PathSampling(p.current).do(p,8,np.random.default_rng(10)))
        p.validate(X)

    def test_binary_sampling_respects_fixed_bits_and_current(self):
        p=InnovationPathProblem(
            Problem(5,xl=[0,0,1,0,0],xu=[1,0,1,1,1],variable_type="binary",
                    objective=lambda X:X.sum(axis=1)+1),
            [1,0,1,0,1])
        X=PathSampling().do(p,50,np.random.default_rng(9))
        np.testing.assert_array_equal(X[0],p.current[0])
        np.testing.assert_array_equal(X[:,1],np.zeros(50))
        np.testing.assert_array_equal(X[:,2],np.ones(50))
        self.assertEqual(X.dtype.kind,"i")
        np.testing.assert_array_equal(X,PathSampling().do(p,50,np.random.default_rng(9)))
        self.assertTrue(np.any(X[1:,0]==0))
        self.assertTrue(np.any(X[1:,0]==1))
        p.validate(X)

    def test_one_sample_and_validation_without_evaluation(self):
        def no_eval(X):
            raise AssertionError("Sampling must not evaluate the base problem")
        p=InnovationPathProblem(Problem(2,xl=0,xu=1,objective=no_eval),[.1,.2])
        np.testing.assert_array_equal(PathSampling().do(p,1,np.random.default_rng(2)),p.current)
        with self.assertRaisesRegex(ValueError,"match"):
            PathSampling([.2,.1]).do(p,1,np.random.default_rng(2))
        for n in (0,-1,True,1.5):
            with self.assertRaises(ValueError):
                PathSampling().do(p,n,np.random.default_rng(2))


class PublicAPITests(unittest.TestCase):
    def test_ordered_multiobjective_path_and_exact_evaluation_budget(self):
        batches=[]
        def objective(X):
            batches.append(X.copy())
            return np.column_stack((5-X.sum(axis=1),6-(X**2).sum(axis=1),
                                    7-X[:,0]))
        p=Problem(3,n_obj=3,xl=0,xu=1,objective=objective,
                  n_ieq_constr=1,inequalities=lambda X:X.sum(axis=1)-2)
        history_callbacks=[]
        w=np.array([.5,.3,.2])
        z=np.array([0.,0.,0.])
        common=dict(current=[0,0,0],z=z,w=w,
                    step_constraints=MinimumRadialProgress(.15),
                    pop_size=10,n_offsprings=7,termination=Termination(n_gen=50,n_eval=47),
                    seed=2,save_history=True,callback=history_callbacks.append)
        result=minimize(p,**common)
        self.assertIsInstance(result,PathResult)
        self.assertIsInstance(result.algorithm,IPBCGA)
        self.assertIsInstance(result.algorithm.selection,PathSelection)
        self.assertIsInstance(result.algorithm.sampling,PathSampling)
        self.assertIsInstance(result.algorithm.survival,RankCrowdingAndAssociation)
        self.assertEqual(result.n_eval,47)
        self.assertEqual(sum(map(len,batches)),47)
        self.assertEqual([len(x) for x in batches],[10,7,7,7,7,7,2])
        self.assertEqual(result.n_gen,7)
        self.assertEqual(len(history_callbacks),result.n_gen)
        self.assertEqual(len(result.history),result.n_gen)
        self.assertGreater(result.n_steps,0)
        self.assertEqual(result.X.shape,(result.n_steps+1,3))
        self.assertEqual(result.F_ip.shape,(result.n_steps+1,2))
        self.assertEqual(result.F_ori.shape,(result.n_steps+1,3))
        expected=np.column_stack((5-result.X.sum(axis=1),
                                  6-(result.X**2).sum(axis=1),7-result.X[:,0]))
        np.testing.assert_allclose(result.F_ori,expected)
        np.testing.assert_allclose(result.objective_scales,[[5,6,7]])
        np.testing.assert_allclose(result.F_normalized,(expected-z)/result.objective_scales)
        np.testing.assert_allclose(result.F_ip[:,0],np.max(result.F_normalized/w,axis=1))
        np.testing.assert_array_equal(result.normalized_aspiration,[[0,0,0]])
        np.testing.assert_allclose(result.F_ip[:,1],np.linalg.norm(result.X,axis=1))
        np.testing.assert_array_equal(result.F,result.F_ip)
        np.testing.assert_array_equal(result.X[0],[0,0,0])
        np.testing.assert_array_equal(result.F_ori[0],[5,6,7])
        self.assertEqual(result.F_ip[0,1],0)
        for state in result.history:
            pop=state.population
            anchor_rows=np.flatnonzero(pop.get("is_anchor"))
            anchor_rows=anchor_rows[np.argsort(pop.get("anchor_order")[anchor_rows])]
            expected_scv=pop.F[:,1]-pop.F[anchor_rows[pop.get("association")],1]
            np.testing.assert_allclose(pop.get("association_scv"),expected_scv)
            np.testing.assert_array_equal(pop.get("association_scv")[anchor_rows],0.)
        np.testing.assert_array_equal(result.path.get("anchor_order"),np.arange(len(result.X)))
        np.testing.assert_array_equal(result.path.get("F_ori"),result.F_ori)
        np.testing.assert_array_equal(result.path.F,result.F_ip)
        np.testing.assert_array_equal(result.algorithm.survival.last_path.X,result.X)
        np.testing.assert_allclose(result.G[:,0],result.X.sum(axis=1)-2)
        self.assertEqual(result.H.shape,(len(result.X),0))
        self.assertTrue(result.path_feasible)
        self.assertEqual(result.transition_feasible.shape,(result.n_steps,))
        self.assertTrue(np.all(result.transition_feasible))
        self.assertEqual(sum(map(len,batches)),47)  # accessors never evaluate
        for state in result.history:
            path=ordered_path(state.population)
            np.testing.assert_array_equal(path.X[0],[0,0,0])
            np.testing.assert_array_equal(path.get("F_ori")[0],[5,6,7])
        repeat=minimize(p,**{**common,"callback":None})
        np.testing.assert_array_equal(result.X,repeat.X)
        np.testing.assert_array_equal(result.F_ip,repeat.F_ip)
        np.testing.assert_array_equal(result.F_ori,repeat.F_ori)

    def test_initial_zero_gap_normalization_uses_evaluated_batch_and_freezes(self):
        calls=[]
        def objective(X):
            calls.append(X.copy())
            return np.column_stack((X[:,0],3-X[:,1]))
        base=Problem(2,2,xl=0,xu=1,objective=objective)
        res=minimize(base,current=[0,0],z=[0,0],w=[.5,.5],
                     step_constraints=MinimumRadialProgress(.1),pop_size=12,
                     termination=("n_gen",4),seed=7,save_history=True)
        self.assertEqual(sum(map(len,calls)),res.n_eval)
        self.assertEqual(res.n_eval,48)
        np.testing.assert_allclose(res.objective_scales,[[np.max(calls[0][:,0]),3.]])
        for state in res.history:
            np.testing.assert_allclose(state.population.F[:,0],
                np.max(state.population.get("F_ori")/res.objective_scales/.5,axis=1))
        self.assertEqual(res.F_ip[0,0],2.)
        self.assertTrue(res.path_feasible)

    def test_export_aligned_final_path_arrays(self):
        batches=[]
        def objective(X):
            batches.append(X.copy())
            return np.column_stack((4-X[:,0],5-X[:,1]))
        p=Problem(2,n_obj=2,xl=[-2,0],xu=[2,6],objective=objective)
        r=minimize(p,current=[-2,0],z=[0,-2],w=[.5,.5],
                   step_constraints=MinimumRadialProgress(.1),pop_size=20,
                   termination=("n_gen",3),seed=4)
        self.assertGreater(r.n_steps,0)
        self.assertEqual(r.n_eval,60)
        archive=io.BytesIO()
        np.savez(archive,X=r.X,F_ip=r.F_ip,F_ori=r.F_ori)
        archive.seek(0)
        with np.load(archive) as path:
            X,F_ip,F_ori=path["X"],path["F_ip"],path["F_ori"]
            np.testing.assert_array_equal(X,r.path.X)
            np.testing.assert_array_equal(X[0],[-2,0])
            np.testing.assert_array_equal(F_ip,r.F_ip)
            np.testing.assert_array_equal(F_ori,r.F_ori)
            np.testing.assert_allclose(F_ori,np.column_stack((4-X[:,0],5-X[:,1])))
            np.testing.assert_allclose(F_ip[:,1],np.linalg.norm((X-[-2,0])/[4,6],axis=1))
        self.assertEqual(sum(map(len,batches)),r.n_eval)

    def test_binary_path_custom_equal_step_rule_and_original_vector(self):
        class ExactAdditions:
            delta=1
            def calculate(self,x_a,f_a,x_p,f_p):
                diff=np.count_nonzero((x_a==0)&(x_p==1))
                cv=self.delta-diff
                return cv,abs(cv),diff
        p=Problem(8,xl=0,xu=1,variable_type="binary",
                  objective=lambda X:9-X.sum(axis=1),
                  n_ieq_constr=1,inequalities=lambda X:X.sum(axis=1)-6)
        rules=StepConstraints([ExactAdditions(),MinimumRadialProgress(.1)],directed_index=0)
        r=minimize(p,current=np.zeros(8),step_constraints=rules,pop_size=35,
                   termination=("n_gen",5),seed=9)
        self.assertIsInstance(r.algorithm.crossover,TwoPointCrossover)
        self.assertIsInstance(r.algorithm.mutation,SwapMutation)
        self.assertGreater(r.n_steps,0)
        self.assertEqual(r.X.dtype.kind,"i")
        np.testing.assert_allclose(r.F_ori[:,0],9-r.X.sum(axis=1))
        np.testing.assert_allclose(r.F_ip[:,0],r.F_ori[:,0])
        np.testing.assert_allclose(r.F_ip[:,1],np.sqrt(r.X.sum(axis=1)))
        np.testing.assert_array_equal(r.step_violations.shape,(len(r.X),2))
        np.testing.assert_array_equal(r.step_violations[0],[0,0])
        for i in range(1,len(r.X)):
            ev=rules.evaluate(r.X[i-1],r.F[i-1],r.X[i],r.F[i])
            np.testing.assert_allclose(r.step_violations[i],ev.violations)
            np.testing.assert_allclose(r.step_residuals[i],ev.residuals)
        self.assertTrue(r.path_feasible)

    def test_limits_stop_at_first_and_initial_only(self):
        p=Problem(3,xl=0,xu=1,objective=lambda X:4-X.sum(axis=1))
        kwargs=dict(current=np.zeros(3),step_constraints=MinimumDecisionDistance(.1),
                    pop_size=10,n_offsprings=7,seed=12)
        r=minimize(p,**kwargs,termination=Termination(n_gen=2,n_eval=100))
        self.assertEqual((r.n_gen,r.n_eval),(2,17))
        r=minimize(p,**kwargs,termination=("n_eval",1))
        self.assertEqual((r.n_gen,r.n_eval),(1,1))
        np.testing.assert_array_equal(r.X,[[0,0,0]])
        self.assertTrue(r.path_feasible)
        self.assertEqual(r.n_steps,0)
        np.testing.assert_array_equal(r.F_ori,[[4]])
        self.assertEqual(len(r.transition_feasible),0)

    def test_impossible_step_returns_only_current_not_ordinary_pareto_front(self):
        p=Problem(2,xl=0,xu=1,objective=lambda X:3-X.sum(axis=1))
        r=minimize(p,current=[0,0],step_constraints=MinimumRadialProgress(3),
                   pop_size=16,termination=("n_gen",2),seed=4)
        self.assertEqual(r.n_steps,0)
        self.assertEqual(len(r.pop),16)
        self.assertTrue(np.any(r.pop.F[:,0]<r.F[0,0]))
        np.testing.assert_array_equal(r.X,[[0,0]])
        self.assertTrue(r.path_feasible)

    def test_custom_crossover_and_mutation_via_facade(self):
        class Cross:
            def __init__(self):
                self.calls=0
            def __call__(self,problem,parents,rng):
                self.calls+=1
                return parents.reshape(-1,problem.n_var).copy()
        class Mut:
            def __init__(self):
                self.calls=0
            def __call__(self,problem,X,rng):
                self.calls+=1
                return np.clip(X+.01,problem.xl,problem.xu)
        p=Problem(2,xl=0,xu=1,objective=lambda X:3-X.sum(axis=1))
        c,m=Cross(),Mut()
        r=minimize(p,current=[0,0],step_constraints=MinimumRadialProgress(.15),
                   pop_size=10,termination=("n_gen",3),seed=8,crossover=c,mutation=m)
        self.assertEqual(r.algorithm.crossover.calls,2)
        self.assertEqual(r.algorithm.mutation.calls,2)
        self.assertEqual(c.calls,0)
        self.assertEqual(m.calls,0)
        self.assertTrue(r.path_feasible)

    def test_elementwise_evaluator_and_feasible_current_validation(self):
        p=ElementwiseProblem(2,xl=0,xu=1,objective=lambda x:3-np.sum(x),
                             n_eq_constr=1,equalities=lambda x:x[0]-x[1])
        r=minimize(p,current=[0,0],step_constraints=MinimumRadialProgress(.1),
                   termination=("n_eval",8),pop_size=8,seed=12)
        self.assertTrue(np.all(r.path.feasible))
        with self.assertRaisesRegex(ValueError,"current solution must be feasible"):
            minimize(p,current=[0,.5],step_constraints=MinimumRadialProgress(.1),
                     termination=("n_eval",8),pop_size=8,seed=12)

    def test_extract_shuffled_population_preserves_aligned_objectives(self):
        p=Problem(2,n_obj=2,xl=0,xu=1,objective=lambda X:np.column_stack((3-X[:,0],3-X[:,1])))
        r=minimize(p,current=[0,0],z=[0,0],w=[.5,.5],step_constraints=MinimumRadialProgress(.1),
                   pop_size=20,termination=("n_gen",2),seed=1)
        p_order=np.random.default_rng(12).permutation(len(r.pop))
        recovered=ordered_path(r.pop[p_order])
        np.testing.assert_array_equal(recovered.X,r.X)
        np.testing.assert_array_equal(recovered.F,r.F_ip)
        np.testing.assert_array_equal(recovered.get("F_ori"),r.F_ori)

    def test_requires_base_problem_and_multiobjective_preferences(self):
        p=Problem(2,2,xl=0,xu=1,objective=lambda X:2-X)
        with self.assertRaises(ValueError):
            minimize(p,current=[0,0],step_constraints=MinimumRadialProgress(.1))
        ip=InnovationPathProblem(p,[0,0],z=[0,0],w=[.5,.5])
        with self.assertRaisesRegex(TypeError,"original base Problem"):
            minimize(ip,current=[0,0],step_constraints=MinimumRadialProgress(.1))
        # Target is deliberately not an input to optimization.
        with self.assertRaises(TypeError):
            minimize(p,current=[0,0],z=[0,0],w=[.5,.5],step_constraints=MinimumRadialProgress(.1),
                     target=[1,1])


if __name__=="__main__":
    unittest.main()
