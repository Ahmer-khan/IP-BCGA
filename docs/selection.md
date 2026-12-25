# Path-based parent selection

The supplied PathSelection is now part of the standalone research layer.
It is not a replaceable user operator in the planned fixed IP-BCGA facade.
Although the original docstring says "round robin", its executable logic
uses alpha-weighted roulette on every mating. The implementation follows
that weighted sampling, not a deterministic round-robin schedule.

## Developer-facing execution

```python
from ipbcga.core import OperatorGA
from ipbcga.ip import PathSampling, PathSelection, RankCrowdingAndAssociation

algorithm = OperatorGA(
    pop_size=100,
    n_offsprings=100,
    sampling=PathSampling(),
    selection=PathSelection(alpha=0.15, pressure=5),
    survival=RankCrowdingAndAssociation(rules, alpha=0.15),
)
```

The selection operator's `do(pop, n_select, rng)` method returns integer
population row indices of shape (n_select, 2); the GA engine translates
these indices into paired decision vectors before crossover. The run-specific
NumPy random generator is used for all sampling. The algorithm always
selects exactly two parents, and sampling tournaments is without replacement.

## First parent: alpha-weighted anchor

Extract anchors using is_anchor and sort by anchor_order rather than using
population row order. The current anchor is the first with count below
stable_generations (default 5). If all counts meet the threshold, use anchor
zero, as in the original; normally the last anchor's count is zero.

Anchor priority is the current anchor, then all later anchors in increasing
order, then earlier anchors in reverse order. For k anchors (k > 1) the
probability of priority position i is

    a = 2 / ((1 + alpha)*k)
    w_i = a * (1 + i*(alpha - 1)/(k-1))

For one anchor its selection probability is 1. The last-current-anchor case
uses effective alpha=1 and therefore uniform anchor weights. The configured
alpha does not change, so if the current anchor moves backward due to a
stability reset, the usual directed weights resume.

## Second parent: tournament

Sample min(pressure, population size - 1) distinct members of the entire
population, excluding the first parent. Default pressure is 5. Neither
the association group nor base feasibility is used to restrict the set
before sampling.

The confirmed v0.2.0 procedure is rank-first:

1. Retain only the sampled members with the minimum rank. A unique
   candidate of that rank wins, even if worse-ranked candidates have
   an exact association match.
2. Compute association differences from the selected first-parent anchor
   ordinal. If any are nonnegative, select the smallest nonnegative
   difference (zero means the same anchor).
3. If multiple candidates have that closest association, choose the one
   with the minimum association SCV.
4. If all minimum-rank candidates have negative association differences,
   choose the one with the maximum association SCV across the entire
   minimum-rank subset (not necessarily the nearest previous association).
5. Exact SCV ties retain the first sampled member.

For a candidate p assigned to anchor a, association SCV is
`F[p,1] - F[a,1]`. This is the original signed radial difference,
independent of the threshold or custom transition rule. An anchor is
associated with itself, so its association SCV is zero. The selector
computes the metric directly from the IP objective matrix, ensuring that
legacy anchor crowding (previous-anchor spacing) cannot affect it.
Survival continues to store legacy crowding and also publishes explicit
`association_scv` metadata. Actual rule-wise step violations and original
constraint violations remain separate.

## Engineering interpretations

- Use the configured alpha rather than the undeclared module-global
  alpha in the original snippet. The last-current-anchor case uses
  uniform weights for that selection call, without changing configured
  alpha.
- Rank-first and SCV tie-breaking supersede the earlier reconstructed
  association-first tournament (versions through 0.1.3).
- Explicit is_anchor and anchor_order metadata preserve anchor identity when
  rows are shuffled. The legacy sentinel option is normalized locally to
  self-association for anchors; no stored population fields are modified.
- The source's unused func_comp argument is omitted. The ranking, association
  and crowding comparator is intrinsic to the research algorithm; only
  crossover and mutation are user-replaceable.
- The user explicitly confirmed that the current solution must satisfy the
  original problem's bounds, variable type and constraints. PathSampling
  always includes it, and survival retains it at anchor order zero. An
  all-infeasible population is therefore invalid for an IP-BCGA run.
  PathSelection raises a clear error for an anchorless population rather than
  inventing an alternative tournament. The callable IP survival wrapper
  validates the current solution against the already evaluated pool and
  checks its retention as the first anchor on each generation; this needs
  no additional objective/constraint call. The migrated PathSampling guarantees inclusion even for a one-point budget.
- When the population contains just one member (e.g. pop_size=1), return
  that row twice so mutation can still generate trials. With more than one,
  the parents are always distinct rows.
- The generator is seeded per run; its stream differs from the historical
  combination of Python random/sample and NumPy global random state.

## Validation

Tests force first-parent choices and each partner-selection branch with
indexed populations, verify priority weights, reordered rows, exact subset
indexing, legacy sentinel behavior, one-anchor or one-member cases, missing
metadata, and rejection of anchorless populations. Additional tests run
the generic GA with actual PathSelection and RankCrowdingAndAssociation on
constrained continuous and binary IP problems, verifying that the current
solution remains the first feasible anchor in every saved generation.
Tests also reject an infeasible current solution even when alternatives
are feasible, reject a sample omitting the current solution, and verify
a one-evaluation initialization budget and equality tolerance. Additional public API tests exercise the migrated PathSampling end-to-end.
These checks are not complete published-algorithm regression.
