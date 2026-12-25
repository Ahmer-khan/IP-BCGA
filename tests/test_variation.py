"""Variation dispatch, binary-domain integrity, and custom operator contracts."""
import unittest
import numpy as np

from ipbcga import (
    Problem, InnovationPathProblem, MinimumRadialProgress, Termination,
    SBX, PM, TwoPointCrossover, SwapMutation,
)
from ipbcga.optimize import minimize
from ipbcga.core import OperatorGA
from ipbcga.ip import RankCrowdingAndAssociation


def sample(problem, n, algorithm):
    # Temporary test hook, not the research PathSampling.
    if problem.variable_type == "binary":
        X = algorithm.rng.integers(problem.xl.astype(int),
                                   problem.xu.astype(int)+1,
                                   size=(n, problem.n_var))
    else:
        X = algorithm.rng.uniform(problem.xl, problem.xu, (n, problem.n_var))
    if isinstance(problem, InnovationPathProblem):
        X[0] = problem.current[0]
    return X


def select(problem, pop, n, algorithm):
    # Temporary test hook, not the research PathSelection.
    return algorithm.rng.integers(len(pop), size=(n, 2))


def survive(problem, pop, n, algorithm):
    return pop[np.argsort(pop.F[:, 0], kind="stable")[:n]]


def binary_problem(n=6, **kwargs):
    return Problem(n, variable_type="binary", xl=kwargs.pop("xl", 0),
                   xu=kwargs.pop("xu", 1), objective=lambda X: 1+X.sum(axis=1),
                   **kwargs)


def ga(**kwargs):
    return OperatorGA(8, n_offsprings=5, sampling=sample, selection=select,
                      survival=survive, **kwargs)


class RecordingCrossover:
    def __init__(self):
        self.shapes = []

    def __call__(self, problem, parents, rng):
        self.shapes.append(parents.shape)
        return parents[:, ::-1, :].reshape(-1, problem.n_var)


class RecordingMutation:
    def __init__(self):
        self.shapes = []

    def __call__(self, problem, X, rng):
        self.shapes.append(X.shape)
        X[:, 0] = 1-X[:, 0]
        return X


class BinaryDomainTests(unittest.TestCase):
    def test_binary_domain_and_dtype(self):
        p = binary_problem(3, xl=[0,0,1], xu=[0,1,1])
        np.testing.assert_array_equal(p.validate([False, True, True]), [[0,1,1]])
        self.assertEqual(p.validate([[0.,1.,1.]]).dtype.kind, "i")
        for bad in ([[0,.5,1]], [[1,1,1]], [[0,1,0]], [[0,2,1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                p.evaluate(bad)
        for xl, xu in ((-1,1), (0,2), (.5,1)):
            with self.subTest(xl=xl,xu=xu), self.assertRaises(ValueError):
                binary_problem(xl=xl,xu=xu)

    def test_type_explicit_not_inferred(self):
        p = Problem(2,xl=0,xu=1,objective=lambda X:X.sum(axis=1))
        self.assertEqual(p.variable_type,"continuous")
        p.validate([[.1,.2]])
        with self.assertRaisesRegex(ValueError, "variable_type"):
            Problem(2,xl=0,xu=1,variable_type="integer")

    def test_binary_transformation_retains_type_and_raw_decisions(self):
        def objective(X):
            self.assertEqual(X.dtype.kind, "i")
            return 10-X.sum(axis=1)
        p=InnovationPathProblem(Problem(3,xl=0,xu=1,variable_type="binary",
                                        objective=objective), [0,0,0])
        self.assertEqual(p.variable_type,"binary")
        self.assertEqual(p.current.dtype.kind,"i")
        np.testing.assert_allclose(p.evaluate([[1,0,1]]),[[8,np.sqrt(2)]])
        with self.assertRaisesRegex(ValueError,"Binary candidates"):
            p.evaluate([[.5,0,1]])
        with self.assertRaisesRegex(ValueError,"Binary candidates"):
            InnovationPathProblem(p.base,[0,.5,1])


class BinaryVariationTests(unittest.TestCase):
    def test_two_point_cross_exchanges_single_contiguous_segment(self):
        p=binary_problem(8)
        parents=np.tile([[0]*8,[1]*8], (100,1,1))
        initial=parents.copy()
        cross=TwoPointCrossover(prob=1)
        Y=cross(p,parents,np.random.default_rng(7))
        np.testing.assert_array_equal(Y,cross(p,parents,np.random.default_rng(7)))
        np.testing.assert_array_equal(parents,initial)
        self.assertEqual(Y.shape,(200,8))
        for a,b in Y.reshape(-1,2,8):
            positions=np.flatnonzero(a)
            self.assertTrue(len(positions)>0)
            self.assertTrue(0<positions[0]<=positions[-1]<7)
            np.testing.assert_array_equal(positions,np.arange(positions[0],positions[-1]+1))
            np.testing.assert_array_equal(a+b,np.ones(8))
        np.testing.assert_array_equal(TwoPointCrossover(prob=0)(p,parents,np.random.default_rng(7)),
                                      parents.reshape(-1,8))

    def test_small_binary_dimensions(self):
        for n in (1,2,3):
            p=binary_problem(n)
            parents=np.array([[[0]*n,[1]*n]])
            Y=TwoPointCrossover(prob=1)(p,parents,np.random.default_rng(1))
            expected={1:[[0],[1]],2:[[0,1],[1,0]],3:[[0,1,0],[1,0,1]]}[n]
            np.testing.assert_array_equal(Y,expected)

    def test_swap_changes_two_positions_and_preserves_cardinality(self):
        p=binary_problem(8,xl=[1,0,0,0,0,0,0,0],xu=[1,1,1,1,1,1,1,0])
        X=np.tile([1,0,1,0,1,0,1,0],(100,1))
        initial=X.copy()
        swap=SwapMutation(prob=1)
        Y=swap(p,X,np.random.default_rng(17))
        np.testing.assert_array_equal(Y,swap(p,X,np.random.default_rng(17)))
        np.testing.assert_array_equal(X,initial)
        np.testing.assert_array_equal(Y.sum(axis=1),X.sum(axis=1))
        np.testing.assert_array_equal(np.count_nonzero(X!=Y,axis=1),np.full(len(X),2))
        np.testing.assert_array_equal(Y[:,[0,-1]],X[:,[0,-1]])
        np.testing.assert_array_equal(SwapMutation(prob=0)(p,X,np.random.default_rng(17)),X)
        p.validate(Y)

    def test_swap_no_possible_move(self):
        p=binary_problem(4,xl=[1,0,0,0],xu=[1,1,1,0])
        X=np.array([[1,0,0,0],[1,1,1,0]])
        np.testing.assert_array_equal(SwapMutation(prob=1)(p,X,np.random.default_rng(1)),X)
        one=binary_problem(1)
        np.testing.assert_array_equal(SwapMutation(prob=1)(one,[[0],[1]],np.random.default_rng(1)),
                                      [[0],[1]])

    def test_fixed_bits_respected_by_crossover(self):
        p=binary_problem(4,xl=[1,0,0,0],xu=[1,1,1,0])
        X=np.array([[[1,0,1,0],[1,1,0,0]]])
        Y=TwoPointCrossover(prob=1)(p,X,np.random.default_rng(1))
        p.validate(Y)
        np.testing.assert_array_equal(Y[:,[0,-1]],X.reshape(-1,4)[:,[0,-1]])

    def test_operator_domain_and_probability_validation(self):
        real=Problem(2,xl=0,xu=1,objective=lambda X:X.sum(axis=1))
        binary=binary_problem(2)
        pair=np.array([[[0,0],[1,1]]])
        X=pair.reshape(-1,2)
        for op,p,data in ((SBX(),binary,pair),(PM(),binary,X),
                          (TwoPointCrossover(),real,pair),(SwapMutation(),real,X)):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError,"requires"):
                op(p,data,np.random.default_rng(2))
        for cls in (TwoPointCrossover,SwapMutation):
            for prob in (-.1,1.1,np.nan):
                with self.assertRaises(ValueError):
                    cls(prob=prob)


class DispatchAndCustomTests(unittest.TestCase):
    def test_defaults_resolve_per_problem_and_reuse(self):
        alg=ga()
        real=Problem(4,xl=0,xu=1,objective=lambda X:X.sum(axis=1))
        self.assertIsNone(alg.crossover)
        real_result=minimize(real,alg,Termination(n_eval=13),seed=2)
        self.assertIsInstance(real_result.algorithm.crossover,SBX)
        self.assertIsInstance(real_result.algorithm.mutation,PM)
        binary_result=minimize(binary_problem(4),real_result.algorithm,Termination(n_eval=13),seed=2)
        self.assertIsInstance(binary_result.algorithm.crossover,TwoPointCrossover)
        self.assertIsInstance(binary_result.algorithm.mutation,SwapMutation)
        self.assertEqual(binary_result.n_eval,13)
        self.assertTrue(np.all((binary_result.pop.X==0)|(binary_result.pop.X==1)))
        self.assertIsNone(alg.crossover)

    def test_override_each_or_both_and_exact_offspring_budget(self):
        p=binary_problem()
        for custom_c,custom_m in ((True,False),(False,True),(True,True)):
            with self.subTest(crossover=custom_c,mutation=custom_m):
                c=RecordingCrossover() if custom_c else None
                m=RecordingMutation() if custom_m else None
                alg=ga(crossover=c,mutation=m)
                r=minimize(p,alg,Termination(n_eval=16),seed=19,save_history=True)
                self.assertEqual(r.n_eval,16)
                self.assertEqual([s.n_eval for s in r.history],[8,13,16])
                self.assertEqual(len(r.pop),8)
                if custom_c:
                    self.assertEqual(r.algorithm.crossover.shapes,[(3,2,6),(2,2,6)])
                    self.assertEqual(c.shapes,[])
                else:
                    self.assertIsInstance(r.algorithm.crossover,TwoPointCrossover)
                if custom_m:
                    self.assertEqual(r.algorithm.mutation.shapes,[(6,6),(4,6)])
                    self.assertEqual(m.shapes,[])
                else:
                    self.assertIsInstance(r.algorithm.mutation,SwapMutation)
                repeat=minimize(p,alg,Termination(n_eval=16),seed=19)
                np.testing.assert_array_equal(r.pop.X,repeat.pop.X)

    def test_invalid_operator_outputs_rejected_before_evaluation(self):
        p=binary_problem()
        for overrides,pattern in (
                ({"crossover":lambda p,x,r:x},"Crossover must return shape"),
                ({"mutation":lambda p,x,r:x[:-1]},"Mutation must return shape"),
                ({"crossover":lambda p,x,r:np.full((len(x)*2,p.n_var),.5)},"Crossover returned invalid"),
                ({"mutation":lambda p,x,r:np.full(x.shape,2)},"Mutation returned invalid")):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError,pattern):
                minimize(p,ga(**overrides),Termination(n_eval=13),seed=3)
        for overrides in ({"crossover":object()},{"mutation":"not callable"}):
            with self.assertRaises(TypeError):
                ga(**overrides)

    def test_custom_operators_in_continuous_problem(self):
        p=Problem(3,xl=0,xu=1,objective=lambda X:X.sum(axis=1))
        def cross(problem,parents,rng):
            avg=parents.mean(axis=1)
            return np.repeat(avg,2,axis=0)
        def mutation(problem,X,rng):
            return np.clip(X+rng.normal(0,.01,size=X.shape),problem.xl,problem.xu)
        r=minimize(p,ga(crossover=cross,mutation=mutation),Termination(n_eval=14),seed=8)
        self.assertEqual(r.n_eval,14)
        p.validate(r.pop.X)

    def test_binary_ip_survival_smoke_seeded(self):
        base=Problem(10,xl=0,xu=1,variable_type="binary",
                     objective=lambda X:11-X.sum(axis=1),
                     n_ieq_constr=1,inequalities=lambda X:X.sum(axis=1)-8)
        p=InnovationPathProblem(base,np.zeros(10))
        alg=OperatorGA(12,sampling=sample,selection=select,
                       survival=RankCrowdingAndAssociation(MinimumRadialProgress(.15)))
        first=minimize(p,alg,Termination(n_eval=47),seed=4,save_history=True)
        second=minimize(p,alg,Termination(n_eval=47),seed=4)
        self.assertEqual(first.n_eval,47)
        np.testing.assert_array_equal(first.pop.X,second.pop.X)
        self.assertGreater(len(first.algorithm.survival.last_path),0)
        for state in first.history:
            self.assertEqual(state.population.X.dtype.kind,"i")
            np.testing.assert_allclose(state.population.F[:,1],
                                       np.sqrt(state.population.X.sum(axis=1)))
            p.validate(state.population.X)


if __name__=="__main__":
    unittest.main()
