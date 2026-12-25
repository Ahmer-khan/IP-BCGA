"""Directed path ranking migrated from the supplied research PathSorting."""
from dataclasses import dataclass
import numpy as np
from .step_constraints import StepConstraints, StepEvaluation


def perpendicular_distance(point, direction):
    """Distance from a point to the line through the origin in direction."""
    point, direction = np.asarray(point, dtype=float), np.asarray(direction, dtype=float)
    if (point.ndim != 1 or direction.shape != point.shape or not len(point)
            or not np.all(np.isfinite(point)) or not np.all(np.isfinite(direction))):
        raise ValueError("point and direction must be matching finite vectors")
    norm = np.linalg.norm(direction)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("direction must have finite positive norm")
    unit = direction / norm
    return float(np.linalg.norm(point - np.dot(point, unit)*unit))


def rank_from_fronts(fronts, n):
    """Map original candidate indices to their zero-based front ranks."""
    rank = np.full(n, 10**16, dtype=np.int64)
    for i, front in enumerate(fronts):
        rank[np.asarray(front, dtype=int)] = i
    return rank


@dataclass(frozen=True)
class PathSortingResult:
    fronts: tuple[np.ndarray, ...]
    rank: np.ndarray
    transitions: tuple[StepEvaluation, ...]
    counts: tuple[int, ...]
    n_constraints: int

    @property
    def path_indices(self):
        """First front in original input indices, in increasing radial order.

        The actual final path and acceptance policy remain the responsibility
        of research survival. See transition diagnostics before assuming feasibility.
        """
        return self.fronts[0] if self.fronts else np.empty(0, dtype=int)

    @property
    def step_residuals(self):
        return self._matrix("residuals")

    @property
    def step_violations(self):
        return self._matrix("violations")

    def _matrix(self, field):
        if not len(self.path_indices):
            return np.empty((0, self.n_constraints))
        return np.asarray([(0.0,)*self.n_constraints] +
                          [getattr(ev, field) for ev in self.transitions], dtype=float)


class PathSorting:
    """Path-aware sorting using generic transition rules.

    The two-stage sort, Pareto dominance, chosen-anchor row reset, directed
    competition and all-front extraction preserve the supplied ranking loop.
    This returns explicit transition diagnostics instead of guessing the
    legacy cd_path downstream semantics.
    """
    def __init__(self, step_constraints, *, performance_scale=None):
        self.steps = (step_constraints if isinstance(step_constraints, StepConstraints)
                      else StepConstraints(step_constraints))
        if performance_scale is not None:
            performance_scale = float(performance_scale)
            if not np.isfinite(performance_scale) or performance_scale <= 0:
                raise ValueError("performance_scale must be positive and finite")
        self.performance_scale = performance_scale

    def do(self, X, F, prev_anch=None, counts=None, Cd=None):
        X, F = np.asarray(X), np.asarray(F, dtype=float)
        if (X.ndim != 2 or F.ndim != 2 or F.shape != (len(X), 2)
                or not np.all(np.isfinite(F)) or X.dtype.kind not in "biuf"
                or not np.all(np.isfinite(X))):
            raise ValueError("X must be a finite decision matrix and F must have shape (len(X), 2)")
        n = len(X)
        if not n:
            return PathSortingResult((), np.empty(0, dtype=int), (), (), len(self.steps.rules))

        # Intentionally preserve the original two argsort calls/tie behavior.
        first_ind = F[:, 0].argsort()
        temp = F[first_ind]
        non_ind = temp[:, 1].argsort()
        ids = first_ind[non_ind]
        ordered_F = F[ids]
        # 1 indicates active incoming dominance; removed rows are marked 2.
        dom_mat = np.zeros((n, n), dtype=np.uint8)
        next_candidate = 0
        evaluations = {}

        def transition(a, p):
            key = (int(a), int(p))
            if key not in evaluations:
                evaluations[key] = self.steps.evaluate(X[a], F[a], X[p], F[p])
            return evaluations[key]

        # Preserve the signed F_a[0] denominator. A strictly lower aspiration
        # ensures positive ASF. Do not silently change the research formula
        # if a zero objective nevertheless occurs (e.g., single-objective
        # inputs or an attained aspiration).
        for i in range(n):
            step_check = i == next_candidate
            if step_check:
                mini = np.inf
                dom_mat[i, :] = 0
            for j in range(i+1, n):
                fa, fp = ordered_F[i], ordered_F[j]
                if ((fp[1] >= fa[1] and fa[0] < fp[0]) or
                        (fp[1] > fa[1] and fa[0] <= fp[0])):
                    dom_mat[j, i] = 1
                elif step_check:
                    ev = transition(ids[i], ids[j])
                    if not ev.feasible:
                        dom_mat[j, i] = 1
                    else:
                        denominator = fa[0]
                        if denominator == 0:
                            if self.performance_scale is None:
                                raise ValueError(
                                    "Directed domination requires nonzero anchor performance. "
                                    "Use a strictly lower aspiration for ASF, or explicitly "
                                    "specify a positive performance_scale for a zero anchor."
                                )
                            denominator = self.performance_scale
                        point = ((fp[0]-fa[0])/denominator, self.steps.coordinate(ev))
                        vio = perpendicular_distance(point, (-1, 1))
                        if vio < mini:
                            if mini != np.inf:
                                dom_mat[next_candidate:j, i] = 1
                            mini = vio
                            next_candidate = j

        fronts = []
        while True:
            front = np.flatnonzero(dom_mat.sum(axis=1) == 0)
            if len(front) == 0:
                break
            fronts.append(ids[front])
            dom_mat[:, front] = 0
            dom_mat[front, :] = 2
        # Resetting all removed rows after clearing columns is equivalent to
        # the original per-row loop for determining subsequent zero-sum rows.
        if sum(map(len, fronts)) != n:
            raise RuntimeError("Directed ranking did not assign every candidate")

        path = fronts[0]
        stats = F if Cd is None else np.asarray(Cd, dtype=float)
        if stats.ndim != 2 or len(stats) != len(F) or not np.all(np.isfinite(stats)):
            raise ValueError("Cd must be a finite per-candidate comparison matrix")
        updated_counts = list(counts) if counts is not None else []
        # Preserve supplied positional count behavior. Caller semantics will
        # be checked against RankingAndAssociation before survival integration.
        if not updated_counts:
            updated_counts.append(0)
        previous = [] if prev_anch is None else prev_anch
        for i in range(1, len(path)):
            try:
                norm = np.linalg.norm(stats[path[i], :] - previous[path[i]])
                if norm <= 1e-4:
                    updated_counts[i-1] += 1
                else:
                    updated_counts[i-1:] = [0]*len(updated_counts[i-1:])
                    break
            except IndexError:
                break
        if len(updated_counts) < len(path):
            updated_counts += [0]*(len(path)-len(updated_counts))
        elif len(updated_counts) > len(path):
            updated_counts = updated_counts[:len(path)]
            updated_counts[-1] = 0

        transitions = tuple(transition(a, p) for a, p in zip(path[:-1], path[1:]))
        rank = rank_from_fronts(fronts, n)
        for front in fronts:
            front.setflags(write=False)
        rank.setflags(write=False)
        return PathSortingResult(tuple(fronts), rank, transitions,
                                 tuple(updated_counts), len(self.steps.rules))
