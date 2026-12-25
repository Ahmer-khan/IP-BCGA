# Migration: supplied main execution call

The research script originally used pymoo 0.6.1.6 and NSGA-II as an execution host for custom
`PathSampling`, `PathSelection`, and `RankCrowdingAndAssociation`.
The supplied settings are eight decision variables, two objectives, population
and offspring sizes 100, alpha 0.15, seed 1, zero initial solution, reference
point [0, 0], weights [0.75, 0.25], eu_tol [0.1, 0.2], termination argument 0.01,
maximum 100 generations and 10,000 evaluations.

ZDT6 is a development benchmark, not a packaged application problem. A
user-defined Problem replaces get_problem in released usage.

## Migration mapping

| Existing identifier | Migration |
| --- | --- |
| get_problem('ZDT6', ...) | User-provided Problem (optional local regression fixture only) |
| MyProblem | Implemented as InnovationPathProblem |
| ASF / Asf | Supplied ASF primitive applied after fixed aspiration/current normalization; the func constructor parameter was unused |
| MMS | Replaced with standalone BoundsNormalizer; both current and candidates are normalized |
| NSGA2 | Fixed IPBCGA algorithm using the internal OperatorGA engine |
| PathSampling | Bounded uniform sampling; includes current; binary extension |
| PathSelection | Anchor-first weighted roulette and association tournament implemented |
| RankCrowdingAndAssociation | Unified feasible/infeasible survival implemented |
| ConstrRankCrowdingAndAssociation | Integrated into the common survival class |
| Association_and_Crowding | Both versions use identical radial difference; unified |
| PathSorting | Generic constraint-driven directed ranking and separate step diagnostics implemented |
| SBX and PM | Standalone continuous-variable default operators; exact parity pending |
| Two-point crossover and swap mutation | Standalone binary-variable default operators |
| Custom variation | Independent optional crossover/mutation callables; validated shapes and domains |
| InnovationPathTermination | Standard Termination(n_gen=..., n_eval=...) |
| minimize | Public fixed IPBCGA facade; generic driver remains in ipbcga.optimize |

The commented-out crossover and mutation options do not disable variation.
Pymoo NSGA-II's interface includes SBX and PM as defaults (see
https://pymoo.org/api/algorithms.html). Our provisional real-valued settings
are SBX eta=15, pair probability=.9, variable probability=.5; PM eta=20,
individual probability=.9, variable probability=min(.5,1/n_var). These are
independent implementations and have not been validated against the original
pymoo version. Duplicate handling, repair, comparison tie-breaking and exact
stopping semantics must be reviewed from the original code/version.

The user confirmed binary defaults of two-point crossover and swap mutation,
and independently configurable custom operators. The engine chooses defaults
from the Problem's explicit variable_type (continuous or binary), preserved by
InnovationPathProblem. The binary default parameters are provisional pending
the research code (both probabilities currently .9; one effective zero-one
swap per selected child). See [variation contracts](variation.md).

## Engine hooks (developer-facing)

```python
from ipbcga.core import OperatorGA
from ipbcga.optimize import minimize
from ipbcga.ip import PathSampling, PathSelection, RankCrowdingAndAssociation
algorithm = OperatorGA(
    pop_size=100,
    n_offsprings=100,
    sampling=PathSampling(),
    selection=PathSelection(alpha=0.15, pressure=5),
    survival=RankCrowdingAndAssociation(rules, alpha=0.15),
)
# This developer-facing input is an already transformed IP problem.
result = minimize(ip_problem, algorithm, termination, seed=1, verbose=True)
# For the ordered path, use ordered_path(result.pop), or the fixed public API.
```

- sampling(problem, n, algorithm) -> decision matrix
- selection(problem, pop, n_matings, algorithm) -> integer (n_matings, 2) parent indices
- survival(problem, evaluated_pool, n_survive, algorithm) -> Population
- crossover(problem, paired_variables, rng) -> decision matrix with two
  children per mating (2*n_matings, n_var)
- mutation(problem, child_matrix, rng) -> same-shape decision matrix
- the engine validates both shape and declared variable domain before evaluation
- algorithm.rng is the per-run random generator
- algorithm.evaluator.n_eval reports engine eval count
- custom termination can subclass Termination and override should_stop(algorithm)
- population.with_fields(rank=..., association=...) attaches immutable metadata;
  fields are retained when slicing or merging populations that all carry them.
  Fields absent from any input (e.g. unevaluated survival rank for offspring)
  are dropped on merge and recomputed by survival.

These are migration interfaces, not a drop-in replacement for pymoo classes.

## Public API (implemented)

```python
from ipbcga import minimize, Termination

result = minimize(
    problem=base_problem,
    current=curr_sol,
    z=z,
    w=w,
    step_constraints=rules,
    alpha=0.15,
    pop_size=100,
    crossover=None,       # Optional custom or configured built-in
    mutation=None,        # Optional custom or configured built-in
    termination=Termination(n_gen=100, n_eval=10000),
    seed=1,
)
```

The current script computes curr_F using Asf(base.evaluate(curr_sol), z, w),
and appends zero. InnovationPathProblem evaluates the ASF after aspiration/current objective
normalization (v0.2.0 onward) and the normalized Euclidean distance from the corrected formulation. current_objectives() computes the complete [performance, 0]
row on demand; it does not perform an extra base evaluation on construction.
Standalone problem evaluation is not automatically counted by the engine.
Original application objectives are retained in F_ori (including the
single-objective case for consistent shape/access) without additional
evaluations. Constraint counts are derived from base.n_ieq_constr and
base.n_eq_constr. The engine preserves original objective values through
population merging, survival and result/history extraction.
The user confirmed that the step value is supplied to PathSorting; G1 and G2
examples represent minimum constraints and the generalized contract also
accepts custom equality/inequality rules. See [step constraints](step_constraints.md).
The user confirmed that radial association/crowding should use differences in
the second objective in all cases, separate from the step-constraint rule.
Association follows the preceding anchor in each half-open radial interval,
including exact-boundary membership in the corresponding anchor. Actual
anchors now associate to their own positions by default. The original
alpha priority is retained. The old cd_path is replaced with
radial spacing on anchors and separate signed residual/SCV diagnostics. See
[survival migration notes](survival.md) for stated engineering decisions.

## Confirmed formulation contract

- The supplied current solution must be feasible with respect to the original
  problem. PathSampling includes it and survival retains it as the first
  anchor without additional evaluations.
- No target solution is required or used in optimization. A target may be
  passed only to a downstream visualization utility.
- For a base problem with one objective, no z/w input is required and
  the input validator returns neither vector.
- For m > 1 base objectives, both z and w are required, with m entries
  per vector. Input vectors may have shape (m,) or (1, m); the internal helper
  returns copies of shape (1, m). We require strictly positive weights because
  the supplied ASF divides by them. They are not normalized or rescaled.
  Supply z in original units. The normalized aspiration is zero and positive reference scales come from distances to current objectives, with zero-gap initialization fallback. The assumed direction is a lower aspiration, yielding positive ASF when
  at least one objective is strictly above its aspiration and none below.
  Directed comparisons needing division by zero fail explicitly unless a
  positive alternative scale is supplied; the ordinary formula is unchanged.
- The transformed IP problem always has two objectives. The base objective
  count and the transformed objective count must not be conflated.
- IP-BCGA is a distinct fixed algorithm; neither the user nor the
  implementation needs a separately selectable NSGA-II algorithm.

## Runnable research preview

The supplied PathSampling uses the seeded form of the original bounded
uniform formula, inserts the current solution at index zero, and extends the
scheme to exact binary decisions. The confirmed termination policy uses
standard generation and/or evaluation limits. The public result returns
the ordered decision path X together with aligned F_ip (also F) and F_ori
objective matrices, not a generic Pareto front and not reevaluated values.

See [public API](public_api.md) for exact output conventions. Version 0.1.0
connects all supplied execution operators; historical numerical regression,
remaining scientific implementation decisions, licensing and release
metadata are still to be confirmed.
