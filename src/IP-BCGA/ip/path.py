"""Ordered path extraction from evaluated survivor metadata."""
import numpy as np


def ordered_path(population):
    """Return the rank-zero anchors in their stored path order, with all fields.

    Do not perform nondominated sorting or evaluate objectives again: the
    directed path is the surviving anchors selected by IP-BCGA.
    """
    if not {"is_anchor", "anchor_order", "rank"} <= population.metadata.keys():
        raise ValueError("Population does not contain IP-BCGA path metadata")
    rows = np.flatnonzero(population.get("is_anchor"))
    order = population.get("anchor_order")
    rows = rows[np.argsort(order[rows], kind="stable")]
    if (not len(rows) or not np.array_equal(order[rows], np.arange(len(rows)))
            or np.any(population.get("rank")[rows] != 0)
            or np.any(~population.feasible[rows])):
        raise ValueError("IP-BCGA requires an ordered path of feasible rank-zero anchors")
    return population[rows]
