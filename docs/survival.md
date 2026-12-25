# Unified IP-BCGA survival and radial association

Both supplied RankingAndAssociation classes share path-ranked feasible
survival. The constrained wrapper obtains extra survivors through Pareto
sorting of positive G residuals and absolute H residuals when the feasible
set does not fill the population. The unified implementation preserves the
base feasibility split, anchor-first selection, alpha-prioritized associated
groups and largest crowding criterion within each group.

## Association and crowding

Both supplied Association_and_Crowding versions calculate the same quantity:

    radial difference = F[candidate, 1] - F[anchor, 1]

For nonanchor candidates, the user confirmed the preceding-anchor rule:
if d_i and d_(i+1) are consecutive distinct anchor radial values, then the
half-open interval [d_i, d_(i+1)) belongs to anchor i. An exact boundary
belongs to the anchor at that value, not the preceding interval. This is
equivalent to choosing the smallest nonnegative radial difference. Before
the first anchor, fall back to that first anchor (greatest negative
difference); at or beyond the last anchor, associate to the last radial
value. If several anchors share a radial value, a nonanchor candidate tied
at that value uses the first in path order. Each actual anchor is assigned
its own ordinal position by default, even if radial values coincide.
The signed difference is the **association SCV**, also used as the
nonanchor crowding value, independent of step-constraint feasibility.
Association SCV of an actual anchor is zero because it self-associates.
Legacy anchor crowding retains successive radial spacing for diagnostics;
the parent-selection comparator uses association SCV, not this spacing. The constrained version's indirect indices
are mapped into the same global population indexing as feasible candidates.
For anchor crowding, use radial difference from the preceding anchor with zero
for the first anchor (interpretation of the user's request for radial
difference in all cases). The separate per-rule step_residuals and
step_violations metadata retain step diagnostics (NaN for nonanchors).

## Metadata

- rank: zero for feasible path anchors; positive for other ranked candidates
- cv_rank: ordinary constraint-space front rank for infeasible candidates; -1
  where not applicable
- association: anchor's ordinal position for associated nonanchors and the
  anchor's own ordinal position for anchors; legacy pool-size sentinel
  remains available internally with anchor_association="sentinel"; -1 if
  no feasible anchors exist
- crowding: radial difference, zero in the absence of feasible anchors
- association_scv: signed distance to each candidate's assigned anchor; zero for anchors
- counts: stability counter for anchors; -1 for nonanchors
- is_anchor and anchor_order: unambiguous explicit path membership and order
- step_residuals / step_violations: rule-wise diagnostics, independent of crowding
- F_ori: original application objective values, propagated from evaluator

Previous anchors are extracted from the previous survivor population, not
from a mixed pool where new offspring lack survival metadata.

## Alpha weights and stability

For j anchor groups the source linear probability weights are

    a = 2 / ((1+alpha)*j)
    w_i = a * (1 + i*(alpha-1)/(j-1)),  i=0,...,j-1

For a single group probability is 1. The order is current anchor through
last anchor, then earlier anchors in reverse. The current anchor is the
first count < 5 (configurable). Counts track persistence of the successor
anchor, preserving the supplied i-1 indexing offset. Comparisons are made
by ordered path position instead of incorrectly indexing a compact old path
matrix with current population indices. The tail resets after the first
changed/missing successor. The tolerance 1e-4 and threshold 5 are retained.
The optional legacy Cd argument in PathSorting is not used by this survival
wrapper; we compare IP objective rows for stability, as the supplied
constrained wrapper does not pass an alternative CV comparison matrix.

## Deliberate engineering decisions to review

- Anchor crowding is successive radial spacing, not the old inconsistent
  scalar cd_path expression; the remaining candidates use radial association.
- The user clarified exact-boundary association. The default is now
  self-position for actual anchors; the latest supplied variant's sentinel
  remains an internal compatibility option. PathSelection distinguishes
  anchors using explicit is_anchor and anchor_order metadata. It translates
  any legacy anchor sentinel to the anchor ordinal locally.
- Empty/exhausted association groups are tracked by anchor identity. This
  fixes index drift in the source roulette when a group is deleted; the
  feasible one-group split uses randomized descending crowding as supplied,
  whereas infeasible splitting retains roulette. A local seeded RNG replaces
  global random(), so exact random-stream parity is not claimed.
- If the first front contains more anchors than the requested capacity,
  retain its contiguous prefix, maintaining ordered transitions and exact
  population size. Review if the research algorithm uses a different policy.
- Infeasible ranks are strictly after the last feasible rank (offset +1),
  fixing collisions with rank zero when the feasible survivors contain only
  anchors. Entirely infeasible populations have cv_rank, positive rank, no
  anchor/association (-1), zero crowding and -1 counts. Their splitting front
  is ranked by ascending aggregate base CV with seeded tie breaking.
  This all-infeasible branch remains a low-level do() diagnostic only. A
  full IP run must include the feasible current solution in the evaluated
  initial population, and every generation retains it at anchor order
  zero. The callable survival wrapper checks this using evaluated
  feasibility and decision vectors, without re-evaluation.
- Base constraint-space sorting uses max(G,0) and abs(H) as supplied, while
  feasibility follows the standalone engine's equality tolerance.
- The survival object's last_path is the retained ordered anchor population.
  last_sorting contains the raw feasible sorting result. Final path acceptance,
  result extraction, research sampling and termination still need their source.
  Parent selection is implemented in [PathSelection](selection.md).

## Regression and integration checks

Association is compared against both original functions on 30 random
populations each, including indirect infeasible indexing. Explicit
half-open interval and exact-boundary tests cover both feasible and
infeasible groups and both supplied step-constraint examples. Tests cover ties,
priority weights, exhaustion, counts with reordered pool rows, constrained
and unconstrained cases, all-infeasible behavior, anchor overflow, metadata
retention and deterministic runs with the generic GA using placeholder
sampling/parent selection. Additional selection integration tests use the
actual PathSelection with fixture sampling. These demonstrate engine
functionality and association parity, not full research-algorithm equivalence.
