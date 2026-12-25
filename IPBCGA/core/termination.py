"""Explicit, composable stopping limits."""
from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class Termination:
    n_gen: int | None = None
    n_eval: int | None = None

    def __post_init__(self):
        if self.n_gen is None and self.n_eval is None:
            raise ValueError("Provide at least one stopping limit")
        for v in (self.n_gen, self.n_eval):
            if v is not None and (not isinstance(v, Integral) or isinstance(v, bool) or v < 1):
                raise ValueError("Stopping limits must be positive integers")

    def reached(self, generation, evaluations):
        return ((self.n_gen is not None and generation >= self.n_gen) or
                (self.n_eval is not None and evaluations >= self.n_eval))

    def should_stop(self, algorithm):
        """Optional additional problem-specific convergence criterion, after survival."""
        return False

    def remaining(self, evaluations):
        return None if self.n_eval is None else max(0, self.n_eval - evaluations)


def as_termination(value):
    if value is None:
        return Termination(n_gen=100)
    if isinstance(value, Termination):
        return value
    if isinstance(value, tuple) and len(value) == 2 and value[0] in ("n_gen", "n_eval"):
        return Termination(**{value[0]: value[1]})
    raise ValueError("Use Termination or ('n_gen', N)/('n_eval', N)")
