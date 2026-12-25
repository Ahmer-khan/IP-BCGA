"""Convert an arbitrary application Problem into the bi-objective IP formulation."""
import numpy as np
from ..core.problem import Problem
from .preferences import IP_N_OBJ, validate_preferences
from .scalarization import asf


from .normalization import AspirationNormalizer, BoundsNormalizer, distance_from_current


class InnovationPathProblem(Problem):
    """A fixed, two-objective transformation of a user-supplied base Problem.

    F[:, 0] is the original scalar objective when base.n_obj == 1, or the
    ASF of aspiration/current-normalized objectives for multiobjective problems
    (horizontal IP plotting axis). Aspiration z is in original objective units.
    F[:, 1] is F_D(x), the normalized Euclidean distance from the fixed
    current solution (vertical IP plotting axis). It is not the distance
    from the zero vector or preceding anchor. F_ori retains the original
    objective matrix in both cases. All base inequality/equality constraints
    are passed through
    unchanged; transition constraints are handled separately by the
    IP-BCGA-specific operators. No target solution is required.
    """
    def __init__(self, base: Problem, current, *, z=None, w=None):
        if not isinstance(base, Problem):
            raise TypeError("base must be an ipbcga Problem or subclass")
        super().__init__(n_var=base.n_var, n_obj=IP_N_OBJ,
                         xl=base.xl, xu=base.xu,
                         n_ieq_constr=base.n_ieq_constr,
                         n_eq_constr=base.n_eq_constr,
                         equality_tolerance=base.equality_tolerance,
                         extra_outputs={"F_ori": base.n_obj},
                         variable_type=base.variable_type)
        curr = base.validate(current)
        if len(curr) != 1:
            raise ValueError("current must be exactly one decision vector")
        self.curr = np.array(curr, dtype=float if self.variable_type == "continuous" else np.int64, copy=True)
        self.curr.setflags(write=False)
        self.base = base
        self.normalizer = BoundsNormalizer(self.xl, self.xu)
        self.n_base_obj = base.n_obj
        self.z, self.w = validate_preferences(base.n_obj, z, w)
        self.objective_normalizer = None
        for v in (self.z, self.w):
            if v is not None:
                v.setflags(write=False)

    @property
    def current(self):
        return self.curr

    @property
    def objective_scales(self):
        """Frozen per-objective reference scales, None until fit/single objective."""
        return None if self.objective_normalizer is None else self.objective_normalizer.scale

    @property
    def normalized_aspiration(self):
        return None if self.z is None else np.zeros_like(self.z)

    def reset_objective_normalization(self):
        """Fit afresh at the start of each fixed IP-BCGA run."""
        self.objective_normalizer = None

    def _evaluate(self, X, out):
        # PathSampling always includes current in the first evaluated batch.
        # A standalone inspection that omits it needs one extra base row to
        # establish the reference, which is outside public minimize's budget.
        initial = self.n_base_obj > 1 and self.objective_normalizer is None
        start = 0
        if initial:
            current_rows = np.flatnonzero(np.all(X == self.curr, axis=1))
            if len(current_rows):
                current_index = int(current_rows[0])
                batch = X
            else:
                batch = np.vstack((self.curr, X))
                current_index = 0
                start = 1
        else:
            batch = X
        raw = self.base.evaluate(batch, ["F", "G", "H"], return_as_dictionary=True)
        if initial:
            self.objective_normalizer = AspirationNormalizer(
                self.z, raw["F"][current_index], raw["F"])
        original = raw["F"][start:]
        if self.n_base_obj == 1:
            performance = original[:, 0]
        else:
            normalized = self.objective_normalizer.transform(original)
            performance = asf(normalized, self.normalized_aspiration, self.w)
        out["F"] = np.column_stack((performance, distance_from_current(self.curr, X, self.normalizer)))
        out["F_ori"] = original
        out["G"], out["H"] = raw["G"][start:], raw["H"][start:]

    def current_objectives(self):
        """Compute current IP objective row [performance, 0].

        This evaluates the base problem once and may fit the reference scales
        if not already fitted. The call is a standalone problem
        evaluation; when counting a run's budget, use the engine's Evaluator.
        """
        return self.evaluate(self.curr, return_values_of="F")
