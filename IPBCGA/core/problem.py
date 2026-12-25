"""Problem contract independent of any optimization library."""
from typing import Callable
from collections.abc import Mapping
import numpy as np


def matrix(value, rows, cols, name):
    arr = np.asarray(value, dtype=float)
    if cols == 1 and arr.shape == (rows,):
        arr = arr.reshape(rows, 1)
    elif rows == 1 and arr.shape == (cols,):
        arr = arr.reshape(1, cols)
    if arr.shape != (rows, cols):
        raise ValueError(f"{name} must have shape {(rows, cols)}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


class Problem:
    """Minimization problem. Inequalities use G <= 0; equalities use H = 0.

    Subclass and override _evaluate(X, out), or provide batch callables.
    X is always shaped (number_of_candidates, n_var). The declared
    variable_type is continuous (default) or binary; binary matrices are
    validated as exact 0/1 values and passed to evaluators as integers.
    """

    def __init__(self, n_var: int, n_obj: int = 1, *, xl, xu,
                 n_ieq_constr: int = 0, n_eq_constr: int = 0,
                 objective: Callable | None = None,
                 inequalities: Callable | None = None,
                 equalities: Callable | None = None,
                 equality_tolerance: float = 1e-6,
                 extra_outputs: Mapping[str, int] | None = None,
                 variable_type: str = "continuous"):
        for name, value, minimum in [
            ("n_var", n_var, 1), ("n_obj", n_obj, 1),
            ("n_ieq_constr", n_ieq_constr, 0), ("n_eq_constr", n_eq_constr, 0)
        ]:
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if variable_type not in ("continuous", "binary"):
            raise ValueError("variable_type must be 'continuous' or 'binary'")
        self.variable_type = variable_type
        self.n_var, self.n_obj = n_var, n_obj
        self.n_ieq_constr, self.n_eq_constr = n_ieq_constr, n_eq_constr
        self.xl = np.broadcast_to(np.asarray(xl, dtype=float), (n_var,)).copy()
        self.xu = np.broadcast_to(np.asarray(xu, dtype=float), (n_var,)).copy()
        if not np.all(np.isfinite(self.xl)) or not np.all(np.isfinite(self.xu)):
            raise ValueError("Bounds must be finite")
        if np.any(self.xl > self.xu):
            raise ValueError("Lower bound exceeds upper bound")
        if self.variable_type == "binary" and (
                not np.all((self.xl == 0) | (self.xl == 1)) or
                not np.all((self.xu == 0) | (self.xu == 1))):
            raise ValueError("Binary bounds must be 0 or 1 (fixed bits are allowed)")
        if not np.isfinite(equality_tolerance) or equality_tolerance < 0:
            raise ValueError("equality_tolerance must be finite and nonnegative")
        self.equality_tolerance = equality_tolerance
        self.objective = objective
        self.inequalities = inequalities
        self.equalities = equalities
        self.extra_outputs = dict(extra_outputs or {})
        for key, cols in self.extra_outputs.items():
            if (not isinstance(key, str) or not key or
                    key in ("F", "G", "H", "X", "CV", "feasible", "metadata")):
                raise ValueError(f"Invalid auxiliary evaluation field: {key!r}")
            if not isinstance(cols, (int, np.integer)) or isinstance(cols, bool) or cols < 1:
                raise ValueError(f"Auxiliary field {key!r} requires a positive column count")

    @property
    def n_constr(self):
        return self.n_ieq_constr + self.n_eq_constr

    @property
    def evaluation_dimensions(self):
        """Declared pointwise output matrices and their column counts."""
        return {"F": self.n_obj, "G": self.n_ieq_constr,
                "H": self.n_eq_constr, **self.extra_outputs}

    def _evaluate(self, X, out):
        if self.objective is None:
            raise NotImplementedError("Supply objective or override _evaluate")
        out["F"] = self.objective(X)
        if self.n_ieq_constr:
            if self.inequalities is None:
                raise ValueError("Missing inequality evaluator")
            out["G"] = self.inequalities(X)
        if self.n_eq_constr:
            if self.equalities is None:
                raise ValueError("Missing equality evaluator")
            out["H"] = self.equalities(X)

    def validate(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.n_var or len(X) == 0:
            raise ValueError(f"X must be nonempty with shape (n, {self.n_var})")
        if X.dtype.kind not in "biuf" or not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite real numbers")
        if self.variable_type == "binary" and not np.all((X == 0) | (X == 1)):
            raise ValueError("Binary candidates must contain only 0 and 1; no rounding is performed")
        if np.any(X < self.xl) or np.any(X > self.xu):
            raise ValueError("Candidate outside problem bounds; repair before evaluation")
        return X.astype(np.int64, copy=False) if self.variable_type == "binary" else X

    def evaluate(self, X, return_values_of=None, *, return_as_dictionary=False):
        """Evaluate objectives and constraints; default to F and declared constraints.

        A batch (including one row) always returns two-dimensional arrays.
        The evaluator explicitly requests every declared output. Auxiliary
        fields are included by default in dictionary form, but not in the
        ordinary F / F,G / F,H / F,G,H return value.
        """
        X = self.validate(X)
        out = {}
        self._evaluate(X, out)
        result = {}
        for name, cols in self.evaluation_dimensions.items():
            if name not in out:
                if cols:
                    raise ValueError(f"Missing evaluation output {name}")
                out[name] = np.empty((len(X), 0))
            result[name] = matrix(out[name], len(X), cols, name)
        if return_values_of is None:
            keys = ["F"]
            if self.n_ieq_constr:
                keys.append("G")
            if self.n_eq_constr:
                keys.append("H")
            if return_as_dictionary:
                keys.extend(self.extra_outputs)
        else:
            keys = [return_values_of] if isinstance(return_values_of, str) else list(return_values_of)
        if not keys or any(key not in result for key in keys):
            raise ValueError(f"Evaluation fields must be among {list(result)}")
        if return_as_dictionary:
            return {key: result[key] for key in keys}
        values = tuple(result[key] for key in keys)
        return values[0] if len(values) == 1 else values


class ElementwiseProblem(Problem):
    """Subclass with _evaluate_one(x, out) for non-vectorized simulators."""

    def _evaluate_one(self, x, out):
        if self.objective is None:
            raise NotImplementedError("Supply objective or override _evaluate_one")
        out["F"] = self.objective(x)
        if self.n_ieq_constr:
            if self.inequalities is None:
                raise ValueError("Missing inequality evaluator")
            out["G"] = self.inequalities(x)
        if self.n_eq_constr:
            if self.equalities is None:
                raise ValueError("Missing equality evaluator")
            out["H"] = self.equalities(x)

    def _evaluate(self, X, out):
        rows = []
        for x in X:
            row = {}
            self._evaluate_one(x, row)
            rows.append(row)
        for key, cols in self.evaluation_dimensions.items():
            if cols:
                out[key] = np.concatenate([matrix(np.atleast_1d(r[key]), 1, cols, key)
                                           for r in rows], axis=0)
