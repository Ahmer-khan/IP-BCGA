"""Unified anchor-first survival for constrained and unconstrained IP-BCGA."""
from numbers import Integral
import numpy as np
from .path_sorting import PathSorting
from .problem import InnovationPathProblem
from .association import (radial_association, anchor_crowding, select_by_association,
                          randomized_argsort)
from ..core.nondominated import nondominated_fronts


def update_anchor_counts(path_F, previous_F, previous_counts, tolerance=1e-4):
    """Count persistence of successive anchors, retaining the source offset.

    counts[i-1] tracks the position-i successor, not position i-1 itself.
    Compare ordered path positions rather than indexing a compact previous
    path by arbitrary new population indices; reset the remaining tail on
    the first changed or missing successor. The last count is zero.
    """
    path_F = np.asarray(path_F)
    previous_F = np.asarray(previous_F)
    previous_counts = np.asarray(previous_counts)
    out = np.zeros(len(path_F), dtype=int)
    for i in range(1, len(path_F)):
        if i >= len(previous_F) or i-1 >= len(previous_counts):
            break
        if np.linalg.norm(path_F[i] - previous_F[i]) > tolerance:
            break
        out[i-1] = max(int(previous_counts[i-1]), 0) + 1
    return out


def current_anchor_index(counts, stable_generations=5):
    """Source prioritization: first count below the stability threshold."""
    ix = np.flatnonzero(np.asarray(counts) < stable_generations)
    return int(ix[0]) if len(ix) else 0


class RankCrowdingAndAssociation:
    """One survival implementation for every original constraint combination.

    Association and crowding are radial differences for both feasible and
    infeasible branches, not step violations. Base constraints alone split
    feasibility. Generic transition constraints are used by PathSorting.
    """
    def __init__(self, step_constraints, alpha=.15, *, stable_generations=5,
                 anchor_tolerance=1e-4, anchor_association="self",
                 performance_scale=None):
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if not isinstance(stable_generations, Integral) or stable_generations < 1:
            raise ValueError("stable_generations must be a positive integer")
        if not np.isfinite(anchor_tolerance) or anchor_tolerance < 0:
            raise ValueError("anchor_tolerance must be finite and nonnegative")
        if anchor_association not in ("sentinel", "self"):
            raise ValueError("anchor_association must be sentinel or self")
        self.sorter = PathSorting(step_constraints, performance_scale=performance_scale)
        self.alpha = float(alpha)
        self.stable_generations = int(stable_generations)
        self.anchor_tolerance = float(anchor_tolerance)
        self.anchor_association = anchor_association
        self.last_sorting = None
        self.last_path = None
        self.current_anchor = None

    def __call__(self, problem, pop, n_survive, algorithm):
        # The user-confirmed IP-BCGA invariant: initialization includes a
        # feasible current solution, which remains the first path anchor.
        # Inspect the already evaluated population, never re-evaluate it.
        ip_problem = isinstance(problem, InnovationPathProblem)
        if ip_problem:
            current_rows = np.all(pop.X == problem.current[0], axis=1)
            if not np.any(current_rows):
                raise ValueError("The evaluated IP population must include the current solution; "
                                 "PathSampling must include it at initialization")
            if not np.any(current_rows & pop.feasible):
                raise ValueError("The current solution must be feasible for the original problem")
        chosen = self.do(pop, n_survive, algorithm.rng,
                         previous=getattr(algorithm, "pop", None))
        if ip_problem:
            first = chosen.get("is_anchor") & (chosen.get("anchor_order") == 0)
            if (not np.any(first) or not np.all(chosen.X[first] == problem.current[0])
                    or not np.all(chosen.feasible[first])):
                raise RuntimeError("IP-BCGA survival must retain the feasible current solution "
                                   "as the first anchor")
        return chosen

    def do(self, pop, n_survive, rng, *, previous=None):
        if not isinstance(n_survive, Integral) or n_survive < 0:
            raise ValueError("n_survive must be a nonnegative integer")
        n_survive = min(n_survive, len(pop))
        if pop.F.shape[1] != 2:
            raise ValueError("IP survival requires two transformed objectives")

        self.last_sorting, self.last_path, self.current_anchor = None, None, None
        n = len(pop)
        native_feasible = pop.feasible
        feasible = np.flatnonzero(native_feasible)
        infeasible = np.flatnonzero(~native_feasible)
        infeasible = infeasible[np.argsort(pop.CV[infeasible, 0], kind="stable")]

        rank = np.full(n, -1, dtype=int)
        cv_rank = np.full(n, -1, dtype=int)
        assoc = np.full(n, -1, dtype=int)
        counts = np.full(n, -1, dtype=int)
        crowding = np.zeros(n)
        anchor_order = np.full(n, -1, dtype=int)
        is_anchor = np.zeros(n, dtype=bool)
        n_rules = len(self.sorter.steps.rules)
        step_residuals = np.full((n, n_rules), np.nan)
        step_violations = np.full((n, n_rules), np.nan)
        survivors = []
        anchors = np.empty(0, dtype=int)

        def annotate_associated(front, k):
            rank[front] = k
            assoc[front], crowding[front] = radial_association(pop.F, anchors, front)

        def take_front(front, *, single_group_sort):
            remaining = n_survive - len(survivors)
            if len(front) <= remaining:
                survivors.extend(front)
            else:
                kept = select_by_association(assoc[front], crowding[front], remaining,
                                             len(anchors), self.current_anchor, self.alpha,
                                             rng, single_group_sort=single_group_sort)
                survivors.extend(front[kept])

        if len(feasible) and n_survive:
            sorting = self.sorter.do(pop.X[feasible], pop.F[feasible])
            self.last_sorting = sorting
            # Preserve path order. If anchors alone exceed capacity, retain a
            # contiguous prefix instead of returning an oversized population.
            anchors = feasible[sorting.path_indices][:n_survive]
            is_anchor[anchors] = True
            anchor_order[anchors] = np.arange(len(anchors))
            rank[anchors] = 0
            assoc[anchors] = (np.arange(len(anchors)) if self.anchor_association == "self"
                              else len(feasible))
            crowding[anchors] = anchor_crowding(pop.F, anchors)
            step_residuals[anchors] = sorting.step_residuals[:len(anchors)]
            step_violations[anchors] = sorting.step_violations[:len(anchors)]

            previous_F = np.empty((0, 2))
            previous_counts = np.empty(0, dtype=int)
            if previous is not None and {"is_anchor", "anchor_order", "counts"} <= previous.metadata.keys():
                old = np.flatnonzero(previous.get("is_anchor"))
                old = old[np.argsort(previous.get("anchor_order")[old])]
                previous_F = previous.F[old]
                previous_counts = previous.get("counts")[old]
            counts[anchors] = update_anchor_counts(pop.F[anchors], previous_F,
                                                    previous_counts, self.anchor_tolerance)
            self.current_anchor = current_anchor_index(counts[anchors], self.stable_generations)
            survivors.extend(anchors)
            for k, front_local in enumerate(sorting.fronts[1:], start=1):
                if len(survivors) >= n_survive:
                    break
                front = feasible[front_local]
                annotate_associated(front, k)
                take_front(front, single_group_sort=True)

        if len(survivors) < n_survive and len(infeasible):
            # Source constraint vector uses positive inequality violations and
            # absolute equality residuals, not objectives or step violations.
            C = np.column_stack((np.maximum(pop.G[infeasible], 0),
                                 np.abs(pop.H[infeasible])))
            max_rank = max((rank[i] for i in survivors), default=0)
            for k, local in enumerate(nondominated_fronts(C)):
                if len(survivors) >= n_survive:
                    break
                front = infeasible[local]
                cv_rank[front] = k
                # Keep infeasible ranks strictly after feasible ranks, and
                # reserve rank 0 for actual anchors.
                if len(anchors):
                    annotate_associated(front, max_rank+k+1)
                    take_front(front, single_group_sort=False)
                else:
                    rank[front] = max_rank+k+1
                    remaining = n_survive-len(survivors)
                    if len(front) <= remaining:
                        survivors.extend(front)
                    else:
                        I = randomized_argsort(pop.CV[front, 0], rng)[:remaining]
                        survivors.extend(front[I])
            # The low-level do() supports standalone arbitrary pool ranking.
            # Actual IP runs cannot reach an entirely infeasible pool: the
            # __call__ wrapper enforces the feasible-current-anchor invariant.

        if len(survivors) != n_survive or len(set(survivors)) != n_survive:
            raise RuntimeError("Survival must return the exact requested number of distinct candidates")
        labeled = pop.with_fields(rank=rank, cv_rank=cv_rank, association=assoc,
                                  crowding=crowding,
                                  association_scv=np.where(is_anchor, 0., crowding),
                                  counts=counts, is_anchor=is_anchor,
                                  anchor_order=anchor_order, step_residuals=step_residuals,
                                  step_violations=step_violations)
        chosen = labeled[np.asarray(survivors, dtype=int)]
        self.last_path = chosen[chosen.get("is_anchor")]
        return chosen
