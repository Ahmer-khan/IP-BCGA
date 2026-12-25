# Transition constraints and PathSorting

## Recommended formulation: a minimum-change inequality

In the standard IP-BCGA formulation, a step constraint specifies a
**minimum acceptable change**. For a transition metric d(a,p) and
a positive threshold delta, use

```text
d(a,p) >= delta
CV  = delta - d(a,p)
SCV = max(0, CV)
```

For example, with `d(a,p) = f_p[1] - f_a[1]`, all radial increments at
least delta are admissible. This is exactly the rule implemented by
`MinimumRadialProgress(delta)`.

The directed-domination mechanism compares admissible transitions by their
relative improvement in the IP performance objective and scaled transition
metric. It is designed to seek better performance while approaching the
minimum-change boundary. It is therefore unnecessary to require an exact
step to encourage approximately uniform steps. Individual increments may
remain larger than delta; boundary convergence depends on the problem,
available population, search budget and other constraints. It is not
enforced by repair or rounding.

For continuously valued transition metrics, a zero-tolerance equality
`d(a,p) == delta` generally defines a much smaller feasible region (often
a lower-dimensional set of measure zero). Random initialization and
variation may produce no exact matches. Even with an equality tolerance,
a narrow feasible band may reject most otherwise useful candidates and
prevent the path from extending. **Avoid exact equality constraints for
continuous minimum-change problems.** Do not use an absolute residual
`abs(delta - diff)` merely to encourage steps close to delta.

### Exceptional exact discrete requirements

Exact equality remains available through the generic rule contract when
it is inherent to the application, particularly with integer-valued
metrics on binary decisions (e.g., add exactly 50 items in one stage).
Such rules should express the true mandatory requirement, and may require
problem-specific initialization, variation or repair to reliably generate
admissible candidates. A binary encoding alone does not imply the need
for equality; prefer an inequality whenever the requirement is a minimum.

### Empirical illustration

A seeded, eight-variable ZDT1 benchmark produced five feasible anchors
(including the origin) under a minimum radial step of 0.1. Its four
increments ranged from 0.1000000585 to 0.1000169953. With a strict equality
of 0.1 the same configuration returned only the origin; a tight equality
tolerance of 0.0001 gave only one transition. See the
[validation results and reproduction instructions](zdt1_validation.md).
This is a single benchmark illustration, not a universal convergence claim.

## Generic rule contract

The application defines a deterministic (side-effect-free) transition rule,
not a base-problem constraint. Its method receives one anchor and one candidate,
using original decision vectors and transformed IP objective vectors. The
following exceptional discrete case illustrates how to express an application
requirement that genuinely demands equality:

```python
class ExactAdditionCount:
    def __init__(self, delta):
        self.delta = delta

    def calculate(self, x_a, f_a, x_p, f_p):
        # Illustration for binary decisions; only 0->1 additions count.
        import numpy as np
        diff = np.count_nonzero((x_a == 0) & (x_p == 1))
        cv = self.delta - diff
        return cv, abs(cv), diff
```

If removals must be prohibited, implement a separate rule or include that
requirement in your transition-constraint violation. The example only counts
additions. For inequalities produce a nonnegative violation appropriate to
the rule; for an exact equality using a signed residual, abs(CV) is appropriate.
The framework does not infer equality vs inequality from the sign of CV.

The supplied examples are implemented as MinimumRadialProgress (G1:
f_p[1]-f_a[1] >= delta) and MinimumDecisionDistance (G2: raw Euclidean
distance >= delta). Both return (delta-diff, max(0, delta-diff), diff).
G2 does not use normalized coordinates unless the user's custom rule requests it.

## Multiple constraints

```python
from ipbcga import StepConstraints, MinimumRadialProgress
rules = StepConstraints(
    [MinimumRadialProgress(0.1), ExactAdditionCount(50)],
    directed_index=0,
)
```

All rules must pass their nonnegative SCV (default tolerance zero). The selected
rule supplies the directed metric, divided by its delta by default.
Custom constraints can specify a positive directed_scale when their rule
does not expose delta. Alternatively, specify directed_coordinate(evaluation)
to define a dimensionless custom coordinate from the complete rule diagnostics.
There is no automatic average, sum, or maximum of unlike units.

## Directed ranking

The developer-facing sorter is now executable:

```python
from ipbcga.ip import PathSorting

sorting = PathSorting(rules)
selection = sorting.do(X, F, prev_anch=previous, counts=counts, Cd=comparison)
fronts = selection.fronts
rank = selection.rank
path = selection.path_indices
step_cv = selection.step_residuals
step_scv = selection.step_violations
counts = selection.counts
```

The implementation preserves the original sort/tie order, Pareto comparison,
chosen-anchor row reset, competition by perpendicular distance, and all-front
extraction. For G1 and nonzero performance, 75 randomized regression fixtures
compare fronts with the supplied reference loop. The original relative
performance coordinate (f_p[0]-f_a[0])/f_a[0] is kept, including its sign.
For multiobjective minimization, the user confirmed the lower-aspiration
direction: with positive weights, if z is componentwise no greater than
F_ori and at least one objective is strictly above its aspiration, ASF is
positive. An attained aspiration vector (F_ori == z) can still give ASF
zero, and a single-objective base problem does not use ASF at all.
At an anchor with zero performance, the original relative expression is
undefined if a directed comparison actually needs it. The sorter raises
a clear ValueError by default in that case. An explicitly supplied positive
performance_scale permits an alternative denominator for zero only; it is
an optional numerical extension, not an automatic or published formula.
An anchor at zero is allowed if no directed comparison requires division.
Nonzero signed values retain the original formula; no clipping, offset or
normalization is applied.

The first front represents the path candidates. Return both its ordered indices
and a rank for every candidate: rank alone does not preserve the order or the
transition diagnostics. Additional acceptance rules and feasibility of the
final accepted path are responsibilities of survival and the ordered result
extraction. See [public API and result diagnostics](public_api.md).

## Relationship to the unified survival implementation

- The supplied legacy cd_path calculates step - F[p,1] - F[a,1], unlike
  G1's delta - (f_p[1]-f_a[1]). The new sorter returns residuals and SCVs per
  rule for every consecutive first-front transition, each with a zero initial
  row; the subsequently supplied survival implementations now use radial
  crowding rather than this legacy cd_path. See [survival notes](survival.md).
- Cd optionally replaces the per-candidate comparison values for count
  updates, as in the source. It does not replace IP F for evaluating rules.
  Original positional count logic is retained and returned as a new tuple
  rather than mutating caller-owned state. Confirm Cd and previous-anchor
  indexing when integrating survival.
- n_stop_if_ranked is unused in the original supplied sorter. All candidates
  are ranked rather than applying an early stop.
- Multiple-rule direction selection and zero-performance scale are explicit
  engineering choices, not claimed as established published IP-BCGA behavior.
- Base-constraint filtering and survival are handled in the unified
  survival layer; PathSorting itself ranks its supplied candidate pool.
