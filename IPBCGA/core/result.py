"""Run results and lightweight iteration records."""
from dataclasses import dataclass
from .population import Population


@dataclass(frozen=True)
class Iteration:
    n_gen: int
    n_eval: int
    population: Population


@dataclass(frozen=True)
class Result:
    algorithm: object
    pop: Population
    opt: Population | None
    n_gen: int
    n_eval: int
    seed: int
    exec_time: float
    history: tuple[Iteration, ...]

    @property
    def X(self):
        return None if self.opt is None else self.opt.X

    @property
    def F(self):
        return None if self.opt is None else self.opt.F

    @property
    def F_ori(self):
        """Original application objectives, when collected by the IP problem."""
        return None if self.opt is None else self.opt.metadata.get("F_ori")

    @property
    def G(self):
        return None if self.opt is None else self.opt.G

    @property
    def H(self):
        return None if self.opt is None else self.opt.H

    @property
    def CV(self):
        return None if self.opt is None else self.opt.CV
