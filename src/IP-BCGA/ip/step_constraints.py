"""Application-defined transition constraints, independent of base feasibility.

Prefer minimum-change inequalities. The directed search seeks performance
improvement while approaching the admissible step boundary; enforcing exact
equality in a continuous metric can prevent extension of the path. Reserve
custom equality rules for genuine exact requirements, e.g. discrete counts.
"""
from dataclasses import dataclass
from numbers import Integral
from typing import Protocol
import numpy as np


class StepConstraint(Protocol):
    """Structural contract: custom classes need not inherit this protocol."""

    def calculate(self, x_a, f_a, x_p, f_p) -> tuple[float, float, float]:
        """Return (signed residual CV, nonnegative violation SCV, transition metric)."""
        ...


def _scalar(value, name):
    a = np.asarray(value)
    if a.ndim != 0 or a.dtype.kind not in "biuf" or not np.isfinite(a):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(a)


def _positive_scale(value, name):
    value = _scalar(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive")
    return value


@dataclass(frozen=True)
class MinimumRadialProgress:
    """G1: minimum increase in distance from the original current solution."""
    delta: float

    def __post_init__(self):
        _positive_scale(self.delta, "delta")

    def calculate(self, x_a, f_a, x_p, f_p):
        diff = float(f_p[1] - f_a[1])
        cv = self.delta - diff
        return cv, max(0.0, cv), diff


@dataclass(frozen=True)
class MinimumDecisionDistance:
    """G2: minimum direct Euclidean distance in supplied decision coordinates.

    Raw coordinates deliberately match the user's supplied G2. Pass a custom
    rule if bounds-normalized, Hamming, cost-based or another metric is desired.
    """
    delta: float

    def __post_init__(self):
        _positive_scale(self.delta, "delta")

    def calculate(self, x_a, f_a, x_p, f_p):
        diff = float(np.linalg.norm(np.asarray(x_a, dtype=float) - np.asarray(x_p, dtype=float)))
        cv = self.delta - diff
        return cv, max(0.0, cv), diff


@dataclass(frozen=True)
class StepEvaluation:
    """Retain individual rule diagnostics instead of aggregating unlike units."""
    residuals: tuple[float, ...]
    violations: tuple[float, ...]
    metrics: tuple[float, ...]
    tolerance: float

    @property
    def feasible(self):
        return all(v <= self.tolerance for v in self.violations)


class StepConstraints:
    """One or more transition rules; all must pass feasibility.

    The directed-domination coordinate is a selected rule's metric / positive
    scale (normally its delta). With multiple rules, explicitly select
    directed_index or supply a custom directed_coordinate(StepEvaluation).
    This avoids guessing how unrelated physical metrics should be combined.
    """
    def __init__(self, rules, *, directed_index=None, directed_scale=None,
                 directed_coordinate=None, tolerance=0.0):
        self.rules = (rules,) if callable(getattr(rules, "calculate", None)) else tuple(rules)
        if not self.rules or not all(callable(getattr(r, "calculate", None)) for r in self.rules):
            raise ValueError("Supply one or more rules implementing calculate(x_a, f_a, x_p, f_p)")
        self.tolerance = _scalar(tolerance, "tolerance")
        if self.tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        self.custom_coordinate = directed_coordinate
        if directed_coordinate is not None:
            if not callable(directed_coordinate) or directed_index is not None or directed_scale is not None:
                raise ValueError("Supply a custom directed_coordinate or a directed index/scale, not both")
            self.directed_index = None
            self.directed_scale = None
        else:
            if directed_index is None:
                if len(self.rules) != 1:
                    raise ValueError("Select directed_index explicitly for multiple step constraints")
                directed_index = 0
            if (not isinstance(directed_index, Integral) or isinstance(directed_index, bool)
                    or not 0 <= directed_index < len(self.rules)):
                raise ValueError("Invalid directed_index")
            self.directed_index = int(directed_index)
            if directed_scale is None:
                directed_scale = getattr(self.rules[self.directed_index], "delta", None)
            self.directed_scale = _positive_scale(directed_scale, "directed_scale (or rule.delta)")

    def evaluate(self, x_a, f_a, x_p, f_p):
        residuals, violations, metrics = [], [], []
        for rule in self.rules:
            cv, scv, diff = rule.calculate(x_a, f_a, x_p, f_p)
            cv = _scalar(cv, "CV")
            scv = _scalar(scv, "SCV")
            diff = _scalar(diff, "diff")
            if scv < 0:
                raise ValueError("SCV must be nonnegative; equality/inequality handling is defined by the rule")
            residuals.append(cv)
            violations.append(scv)
            metrics.append(diff)
        return StepEvaluation(tuple(residuals), tuple(violations), tuple(metrics), self.tolerance)

    def coordinate(self, evaluation):
        """Return a dimensionless directed coordinate, not a feasibility test."""
        value = (self.custom_coordinate(evaluation) if self.custom_coordinate is not None
                 else evaluation.metrics[self.directed_index] / self.directed_scale)
        return _scalar(value, "directed coordinate")
