"""Radial association and shared alpha-weighted survival utilities."""
import numpy as np


def radial_association(F, anchors, candidates):
    """Associate with closest preceding radial anchor, else nearest following.

    All indices refer to rows in the same F matrix. For ordered anchors with
    radial values d_i < d_(i+1), the interval [d_i, d_(i+1)) belongs to
    anchor i. A point exactly at an anchor's radial value belongs to that
    anchor (the first in path order if several share that value). Before
    the first anchor and after the last anchor, use the respective endpoint.

    Returned associations are positions within anchors; crowding is the
    signed difference F_p[1]-F_a[1]. This is independent of application-
    defined step constraints. Survival handles anchors' own metadata
    separately from the associated nonanchor candidates.
    """
    F = np.asarray(F, dtype=float)
    anchors = np.asarray(anchors, dtype=int)
    candidates = np.asarray(candidates, dtype=int)
    if F.ndim != 2 or F.shape[1] != 2 or not np.isfinite(F).all():
        raise ValueError("F must be a finite two-objective matrix")
    if (anchors.ndim != 1 or candidates.ndim != 1 or not len(anchors)
            or np.any(anchors < 0) or np.any(anchors >= len(F))
            or np.any(candidates < 0) or np.any(candidates >= len(F))):
        raise ValueError("Association requires valid anchor and candidate indices")
    diff = F[candidates, 1, None] - F[anchors, 1][None, :]
    has_predecessor = np.any(diff >= 0, axis=1)
    preceding = np.argmin(np.where(diff >= 0, diff, np.inf), axis=1)
    following = np.argmax(diff, axis=1)
    assoc = np.where(has_predecessor, preceding, following)
    return assoc, diff[np.arange(len(candidates)), assoc]


def anchor_crowding(F, anchors):
    """Spacing from previous anchor in objective 2; first anchor has zero."""
    radial = np.asarray(F)[np.asarray(anchors, dtype=int), 1]
    return np.diff(radial, prepend=radial[0]) if len(radial) else np.empty(0)


def priority_order(n_anchors, current_anchor):
    """Prioritize the current and later anchors, followed by earlier anchors in reverse."""
    if not 0 <= current_anchor < n_anchors:
        raise ValueError("Invalid current anchor")
    return list(range(current_anchor, n_anchors)) + list(range(current_anchor-1, -1, -1))


def alpha_weights(n, alpha):
    """Linear weights from the research formula; normalized for numerical rounding."""
    if n < 1 or not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Need a nonempty group count and alpha in [0, 1]")
    if n == 1:
        return np.ones(1)
    a = 2 / ((1 + alpha)*n)
    weights = a*np.linspace(1., alpha, n)
    return weights/weights.sum()


def randomized_argsort(values, rng, *, descending=False):
    """Seeded randomized tie breaking, without relying on global random state."""
    values = np.asarray(values, dtype=float)
    order = rng.permutation(len(values))
    return order[np.argsort((-values if descending else values)[order], kind="stable")]


def select_by_association(association, crowding, n_select, n_anchors,
                          current_anchor, alpha, rng, *, single_group_sort=True):
    """Select distinct front-local candidate indices using anchor roulette.

    When only one association is represented, the latest feasible branch
    sorts by crowding with seeded random tie breaking. Otherwise pick an
    anchor according to its priority weights, then the largest crowding
    within that group. Remove exhausted groups by anchor ID, not mutable
    list position.
    """
    association = np.asarray(association)
    crowding = np.asarray(crowding, dtype=float)
    if (association.ndim != 1 or crowding.shape != association.shape
            or association.dtype.kind not in "iu" or np.any(association < 0)
            or np.any(association >= n_anchors) or np.any(np.isnan(crowding))):
        raise ValueError("Invalid association/crowding arrays")
    if not 0 <= n_select <= len(association):
        raise ValueError("Invalid number of survivors")
    if n_select == 0:
        return np.empty(0, dtype=int)
    if n_select == len(association):
        return np.arange(len(association))
    if single_group_sort and len(np.unique(association)) == 1:
        return randomized_argsort(crowding, rng, descending=True)[:n_select]
    order = priority_order(n_anchors, current_anchor)
    groups = {a: list(np.flatnonzero(association == a)) for a in order}
    selected = []
    while len(selected) < n_select:
        if not order:
            raise RuntimeError("No association groups remain")
        m = int(rng.choice(len(order), p=alpha_weights(len(order), alpha)))
        aid = order[m]
        group = groups[aid]
        if not group:
            order.pop(m)
            continue
        best = int(np.argmax(crowding[group]))
        selected.append(group.pop(best))
    return np.asarray(selected, dtype=int)
