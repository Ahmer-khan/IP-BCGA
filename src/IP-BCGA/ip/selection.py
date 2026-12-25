"""Anchor-first mating selection migrated from the supplied PathSelection."""
from numbers import Integral
import numpy as np

from .association import alpha_weights, priority_order
from .survival import current_anchor_index


def _path_partner(tournament, selected_anchor, rank, association, association_scv):
    """Return the partner using the confirmed rank-first tournament.

    Among minimum-rank candidates, prefer the closest nonnegative
    association difference (zero is the selected anchor's association).
    Within that group minimize the signed association SCV. If all tied
    candidates belong to earlier anchors, maximize association SCV across
    the entire minimum-rank subset. Exact ties retain sampled order.
    """
    best_rank = rank[tournament].min()
    tied = tournament[rank[tournament] == best_rank]
    if len(tied) == 1:
        return int(tied[0])

    difference = association[tied] - selected_anchor
    following = difference >= 0
    if np.any(following):
        closest = tied[following & (difference == difference[following].min())]
        return int(closest[np.argmin(association_scv[closest])])
    return int(tied[np.argmax(association_scv[tied])])


class PathSelection:
    """Fixed IP-BCGA parent selection with an alpha-weighted anchor first.

    The supplied loop samples anchors by weighted roulette, not a strict
    round-robin schedule. Each partner tournament samples at most pressure
    distinct population rows, excluding the chosen first parent.

    Unlike the pymoo operator, the return value is an integer matrix of
    population indices, shape (n_select, 2). The engine dereferences these
    indices for crossover. A run's seeded NumPy RNG replaces global random
    and sample calls.
    """

    def __init__(self, alpha=0.15, pressure=5, *, stable_generations=5):
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        for name, value in (("pressure", pressure),
                            ("stable_generations", stable_generations)):
            if (not isinstance(value, Integral) or isinstance(value, (bool, np.bool_))
                    or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        self.alpha = float(alpha)
        self.pressure = int(pressure)
        self.stable_generations = int(stable_generations)

    def __call__(self, problem, pop, n_select, algorithm):
        return self.do(pop, n_select, algorithm.rng)

    def do(self, pop, n_select, rng):
        if (not isinstance(n_select, Integral) or isinstance(n_select, (bool, np.bool_))
                or n_select < 0):
            raise ValueError("n_select must be a nonnegative integer")
        pairs = np.empty((n_select, 2), dtype=int)
        if not n_select:
            return pairs
        n = len(pop)
        if not n:
            raise ValueError("PathSelection requires a nonempty population")
        if pop.F.shape[1] != 2:
            raise ValueError("PathSelection requires two transformed IP objectives")

        required = ("rank", "association", "counts", "is_anchor", "anchor_order")
        if not set(required) <= pop.metadata.keys():
            raise ValueError("PathSelection requires survival rank, association, "
                             "counts, is_anchor and anchor_order metadata")
        rank, association, counts, is_anchor, anchor_order = (
            np.asarray(pop.get(name)) for name in required
        )
        if any(a.shape != (n,) for a in (rank, association, counts,
                                         is_anchor, anchor_order)):
            raise ValueError("PathSelection metadata must contain one scalar per candidate")
        if (any(a.dtype.kind not in "iu" for a in (rank, association, counts, anchor_order))
                or is_anchor.dtype.kind != "b" or np.any(rank < 0)):
            raise ValueError("PathSelection received invalid rank/association/count metadata")
        anchors = np.flatnonzero(is_anchor)
        anchors = anchors[np.argsort(anchor_order[anchors], kind="stable")]
        if (not np.array_equal(anchor_order[anchors], np.arange(len(anchors)))
                or np.any(rank[anchors] != 0) or np.any(rank[~is_anchor] == 0)
                or np.any(counts[anchors] < 0) or np.any(~pop.feasible[anchors])):
            raise ValueError("Anchor membership, order or stability metadata is inconsistent")
        if not len(anchors):
            raise ValueError("PathSelection requires a feasible current-solution anchor")
        if (np.any(np.diff(pop.F[anchors, 1]) < 0)
                or np.any(association[~is_anchor] < 0)
                or np.any(association[~is_anchor] >= len(anchors))):
            raise ValueError("Anchor order or nonanchor association is inconsistent")
        # Explicit path membership is authoritative. Normalize a legacy
        # anchor sentinel to its own ordinal locally, without changing pop.
        association = association.astype(int, copy=True)
        association[anchors] = np.arange(len(anchors))
        # SCV is the signed radial difference to EACH candidate's own
        # assigned anchor, not to the first parent. Anchors self-associate,
        # so their association SCV is zero, unlike legacy anchor crowding.
        association_scv = pop.F[:, 1] - pop.F[anchors[association], 1]
        current = current_anchor_index(counts[anchors], self.stable_generations)
        order = np.asarray(priority_order(len(anchors), current), dtype=int)
        # The source intended alpha=1 when the current anchor is the last,
        # but changed self.alpha after computing weights from global alpha.
        # Apply the uniform policy now, without mutating the configured alpha.
        effective_alpha = 1.0 if current == len(anchors)-1 else self.alpha
        weighted_anchors = anchors[order]
        weights = alpha_weights(len(anchors), effective_alpha)

        # A population of size one cannot form a distinct mating pair. Keep
        # the lone member as both parents so mutation can still produce trials.
        if n == 1:
            pairs.fill(0)
            return pairs

        all_rows = np.arange(n)
        for i in range(n_select):
            first = int(rng.choice(weighted_anchors, p=weights))
            available = all_rows[all_rows != first]
            tournament = rng.choice(available, size=min(self.pressure, len(available)),
                                    replace=False)
            second = _path_partner(tournament, int(anchor_order[first]), rank,
                                   association, association_scv)
            pairs[i] = first, second
        return pairs
