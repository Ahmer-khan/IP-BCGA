# IP-BCGA

**Version 0.2.0 — runnable standalone research preview.**

IP-BCGA solves Innovation Path Problems (IPP) by searching for an ordered
sequence of intermediate solutions starting at a feasible current design.
It transforms a user-defined optimization problem into a bi-objective IP
problem and uses the research-specific directed ranking, anchor association,
parent selection and survival operators.

The package does not depend on pymoo. NumPy is the only runtime dependency.
The complete standalone execution pipeline is implemented; numerical and
scientific equivalence with the original research implementation has not yet
been established. No target solution or target evaluator is required.

## Citation

If you use IP-BCGA in your research, please cite the dissertation that
introduces the Innovation Path framework and its optimization methodology:

Khan, A. (2026). *Innovation Path: Nature-Inspired Optimization for Transitional
Evolution* [Doctoral dissertation, Michigan State University].

```bibtex
@phdthesis{khan2026innovationpath,
  author = {Khan, Ahmer},
  title  = {{Innovation Path}: Nature-Inspired Optimization for Transitional Evolution},
  school = {Michigan State University},
  year   = {2026}
}
```

Citation metadata is provided in [CITATION.cff](CITATION.cff) and a
ready-to-import BibTeX record in [CITATION.bib](CITATION.bib).
For reproducibility, also report the IP-BCGA version and relevant run
settings (including the seed, evaluation budget and transition rules).

## Installation

Python 3.10+ is required. In the repository directory:

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/continuous_path.py
python examples/binary_path.py
```

## Quick start: a user-defined multiobjective problem

```python
import numpy as np
from ipbcga import Problem, MinimumRadialProgress, Termination, minimize

# Provide your own application's objective evaluator and constraints.
# The small numerical problem below is only an illustrative example.
problem = Problem(
    n_var=4,
    n_obj=3,
    xl=0,
    xu=1,
    objective=lambda X: np.column_stack((
        6-X.sum(axis=1),
        7-(X**2).sum(axis=1),
        5-X[:, 0],
    )),
    n_ieq_constr=1,
    inequalities=lambda X: X.sum(axis=1)-2.5,
)

res = minimize(
    problem=problem,
    current=np.zeros(problem.n_var),
    z=[0, 0, 0],
    w=[0.5, 0.3, 0.2],
    step_constraints=MinimumRadialProgress(delta=0.15),
    pop_size=100,
    alpha=0.15,
    termination=Termination(n_gen=100, n_eval=10000),
    seed=1,
    verbose=True,
)

print(res.X)       # ordered decisions (k, n_var)
print(res.F_ip)    # IPP objectives (k, 2); res.F is an alias
print(res.F_ori)   # original objectives (k, n_obj)
```

The source problem can be single- or multiobjective, constrained or
unconstrained. For a single-objective base problem, omit `z` and `w`.
The current solution must satisfy the original problem's bounds, variable
type, and constraints. IP-BCGA automatically inserts it in the initialization
and preserves it as the first feasible anchor.

There is no bundled benchmark/problem catalog and no user-selected
optimization algorithm.

## Problem interface

A batch objective evaluator receives `X` with shape
`(n_candidates, n_var)` and returns `(n_candidates, n_obj)`. An individual
objective may also be returned as a vector of length n_candidates.
All objectives are minimized. Optional base constraint evaluators follow
the conventions `G <= 0` for inequalities and `H = 0` for equalities
(with a configurable equality tolerance, default 1e-6).

For problems that evaluate objectives and constraints together, subclass
`Problem` and implement `_evaluate(self, X, out)`, assigning `out["F"]`,
`out["G"]` and `out["H"]` as declared. For one-design-at-a-time simulators,
subclass `ElementwiseProblem` and implement `_evaluate_one`, or provide its
elementwise evaluator callables.

`problem.evaluate(X)` returns the objective matrix and declared constraints
(F alone, F/G, F/H, or F/G/H). Use `return_values_of="F"` or
`return_as_dictionary=True` for explicit outputs. The standalone interface
does not attempt to reproduce the full pymoo API.

Declare `variable_type="binary"` for a binary decision vector with 0/1
bounds; the default is `"continuous"`, even when real-variable bounds
happen to equal 0 and 1. Binary decisions must contain exact bits and are
passed to the evaluator as integer arrays. A variable with equal lower and
upper bounds is fixed.

## IPP transformation

For a base problem with m objectives, the internal IP problem always
has **two** objectives:

1. **Performance objective:** the original scalar objective when m=1, or
   the achievement scalarizing function (ASF) of the normalized objectives
   when m>1.
   This is column 0 of `res.F_ip` (the horizontal axis in IPP plots).
2. **Difference objective F_D(x):** Euclidean distance from the fixed
   original current solution, after both decision vectors are normalized
   using the variable bounds. This is column 1 of `res.F_ip` (the vertical
   axis in IPP plots). It is zero for the current solution, even when that
   solution is not the zero vector, and is not the distance from the
   previous anchor.

For multiobjective problems provide an aspiration vector `z` **in the
original objective units** and strictly positive preference weights `w`.
Do not normalize either the input evaluation function or the aspiration
yourself. IP-BCGA uses the current objective vector as a fixed scale:

```python
scale = abs(F_current - z)
F_normalized = (F_ori - z) / scale
z_normalized = np.zeros_like(z)
F_ASF = np.max((F_normalized - z_normalized) / w, axis=1)
```

In particular, the normalized aspiration is the zero vector, whatever the
original aspiration values were. No ideal/nadir bounds are required, weight
values are not renormalized, and normalized objective values are not clipped
to [0,1]. If a current objective equals its aspiration, use the largest
absolute gap from that aspiration in the first evaluated population for
that coordinate. If all those gaps are zero, use one original objective
unit and emit a warning. Scale fitting occurs once from the initialization
batch, without extra optimization evaluations; subsequent evaluations
retain the same scales. Original objective vectors are always retained in
`res.F_ori`. Single-objective problems use their original objective directly.

Choose a sufficiently low aspiration for minimization to avoid zero ASF
where the relative directed-domination denominator is required. An explicit
positive `performance_scale` provides the documented zero-denominator
alternative. See [directed ranking](docs/step_constraints.md#directed-ranking).

The public `minimize` converts the base problem automatically, retaining
original objective values, base constraints, bounds and variable type.
For inspecting the transformation only, `InnovationPathProblem` is separately
available:

```python
from ipbcga import InnovationPathProblem

ip_problem = InnovationPathProblem(
    problem, current=np.zeros(problem.n_var),
    z=[0, 0, 0], w=[0.5, 0.3, 0.2]
)
F_ip = ip_problem.evaluate(np.zeros((1, problem.n_var)), return_values_of="F")
```

This manual evaluation is outside the optimization budget; it is not
needed before calling `minimize`. If the first manual batch omits the
current solution, one additional current objective row is evaluated for
reference fitting. For zero-gap scaling in manual use, include a
representative initial batch with the current solution. The public
optimizer always fits from its own initial batch.

## Transition constraints

Transition (step) constraints differ from base-problem constraints. A rule
evaluates the transition from an earlier anchor to a potential next design.
Any object implementing `calculate(x_a, f_a, x_p, f_p)` is accepted, returning
three scalars: signed residual CV, nonnegative violation SCV, and the rule's
transition metric. Here `f_a` and `f_p` are the two IP objective vectors;
`x_a` and `x_p` are the original decision coordinates.

Two built-in examples are included:

```python
from ipbcga import MinimumRadialProgress, MinimumDecisionDistance

rules = MinimumRadialProgress(0.1)     # G1: minimum radial progress
rules = MinimumDecisionDistance(0.1)  # G2: minimum raw decision distance
```

**Use inequality step constraints by default.** Specify the minimum
acceptable change, such as `f_p[1] - f_a[1] >= delta`, not an exact change.
The directed-domination search is designed to seek improved performance
while approaching the minimum-change boundary; it does not require
equality to achieve approximately uniform steps. Boundary convergence is
a search objective, not a guarantee for every problem or run.

Exact equality is discouraged for continuous variables: a stochastic
population may almost never produce a candidate with exactly the required
change, and a narrow tolerance may prevent the path from progressing.
Keep equality rules for special discrete applications where an exact
quantity is mandatory, such as adding exactly 50 binary-selected items per
step. Do not replace an application's genuine equality requirement with an
inequality if doing so changes its meaning.

Multiple step rules can be passed via `StepConstraints`. All must satisfy the
configured violation tolerance; designate a rule/scale (or a custom
coordinate) for directed domination. The custom-rule interface supports
inequalities and exceptional discrete equalities as well as application
metrics such as cost and cardinality. See
[step constraints and path sorting](docs/step_constraints.md) and the
[historical ZDT1 step-constraint validation](docs/zdt1_validation.md) and
[updated v0.2.0 ZDT1 results](docs/zdt1_v020_validation.md).

## Binary optimization and custom genetic operators

Declare the base `Problem(..., variable_type="binary", xl=0, xu=1)`.
The engine uses the following defaults automatically:

| Variable type | Initialization | Crossover | Mutation |
| --- | --- | --- | --- |
| Continuous | Bounded uniform random | SBX | PM |
| Binary | Uniform allowed bits | TwoPointCrossover | SwapMutation |

Both initializers insert the current solution at row zero. The original
continuous sampling formula is preserved; discrete initialization is an
extension of that supplied formula to binary problems.

All four variation operators are importable from `ipbcga`. Override either
or both independently using `crossover=...` and `mutation=...` in
`minimize`. Functions and callable objects are supported, with shape and
variable-domain validation and a provided seeded random generator.

Binary swap mutation preserves its input child's number of active bits;
two-point crossover does not necessarily preserve cardinality. A successful
swap exchanges one mutable zero with one mutable one. Specialized
application-specific feasibility or repair can be provided inside custom
variation. See [customizable genetic operators](docs/variation.md).

## Parent selection

The first parent is an alpha-weighted anchor. Sample up to `pressure`
distinct other population members without replacement (default 5).
Retain only those with minimum rank in the tournament; if several remain,
prefer the smallest nonnegative association difference from the first
parent's anchor. Within that association choose the smallest association
SCV. If all remaining candidates are associated with earlier anchors,
choose the greatest association SCV across the minimum-rank subset.
Association SCV is the signed IP distance difference from a candidate's
**own assigned anchor**, not a step-constraint violation. See
[selection](docs/selection.md).

## Termination and options

```python
termination = ("n_gen", 100)                # generation limit
termination = ("n_eval", 10000)             # evaluation limit
termination = Termination(n_gen=100, n_eval=10000)  # first limit reached
```

Generation 1 is initialization. The evaluation limit includes every evaluated
candidate, including the current solution; the final batch may be smaller
to respect the cap. If the budget is one, only the current solution is
evaluated. The current-solution feasibility check and final result extraction
perform no additional base evaluation. If no termination is supplied, the
default is 100 generations.

| Keyword | Default | Purpose |
| --- | --- | --- |
| `pop_size` | 100 | Population capacity |
| `n_offsprings` | population size | Requested children per generation |
| `alpha` | 0.15 | Anchor priority weighting |
| `pressure` | 5 | Maximum partner tournament size |
| `stable_generations` | 5 | Anchor stability count threshold |
| `anchor_tolerance` | 1e-4 | Stability comparison tolerance |
| `performance_scale` | None | Explicit zero-denominator alternative |
| `crossover`, `mutation` | type-aware defaults | Optional customized variation |
| `seed` | generated | RNG seed for reproducibility |
| `verbose` | False | Report generation/evaluation progress |
| `save_history` | False | Retain evaluated generation snapshots |
| `callback` | None | Receive an Iteration record after each generation |

No additional special path-convergence termination is applied.

## Results

The result is a `PathResult`. All path matrices are two-dimensional and have
k rows, one per ordered anchor; row zero is the original current design.
The two objective spaces refer to the same decision vector at each row:

| Attribute | Shape / type | Meaning |
| --- | --- | --- |
| `res.X` | (k, n_var) | Ordered decisions |
| `res.F_ip`, `res.F` | (k, 2) | Transformed IPP objectives |
| `res.F_ori` | (k, n_obj) | Original objective matrix |
| `res.F_normalized` | (k, n_obj) or None | Aspiration/current-reference-normalized original objectives |
| `res.objective_scales` | (1, n_obj) or None | Fixed objective scales used by ASF |
| `res.normalized_aspiration` | (1, n_obj) or None | Zero vector in ASF coordinates |
| `res.G`, `res.H` | (k, n_ieq_constr), (k, n_eq_constr) | Original constraint evaluations |
| `res.CV` | (k, 1) | Original aggregate constraint violation |
| `res.step_residuals`, `res.step_violations` | (k, n_rules) | Rule-wise signed residuals and violations; row 0 is zero |
| `res.transition_feasible` | (k-1,) | Feasibility of each consecutive transition |
| `res.path_feasible` | bool | All stored base and transition constraints satisfied |
| `res.n_steps` | int | Number of transitions (k-1) |
| `res.path`, `res.opt` | Population | Ordered anchors with all evaluated metadata |
| `res.pop` | Population | Entire final evaluated population, including nonanchors |
| `res.n_gen`, `res.n_eval`, `res.seed`, `res.exec_time` | scalars | Run accounting |
| `res.history` | tuple | Optional iteration records with population snapshots |

For example, `res.F_ori[:, 0]` gives the first original objective along
the path, and `res.F_ip[:, 1]` gives distance from the current design.
Each `res.X[i]` is the complete original decision vector of anchor i, not
its normalized coordinates or the entire final population. All three arrays
are aligned and can be used directly without additional evaluations.
Nonanchor population evaluations are available through `res.pop.F` and
`res.pop.get("F_ori")`.

### Export and plot the final path

Save the ordered decisions and both evaluation matrices together using NumPy:

```python
np.savez("innovation_path.npz", X=res.X, F_ip=res.F_ip, F_ori=res.F_ori)
# For a multiobjective run, also retain res.objective_scales and z/w
# to reproduce the normalized ASF coordinates.

with np.load("innovation_path.npz") as path:
    X, F_ip, F_ori = path["X"], path["F_ip"], path["F_ori"]
```

The following optional example uses Matplotlib (install separately with
`python -m pip install matplotlib`):

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

# Ordered path in the transformed IPP objective space.
axes[0].plot(res.F_ip[:, 0], res.F_ip[:, 1], "o-")
axes[0].set(xlabel="ASF" if problem.n_obj > 1 else "Original objective",
            ylabel=r"$F_D(x)$: difference from current solution")

# Changes in the first original objective and first decision variable.
steps = np.arange(len(res.X))
axes[1].plot(steps, res.F_ori[:, 0], "o-")
axes[1].set(xlabel="Anchor index", ylabel="Original objective 1")
axes[2].plot(steps, res.X[:, 0], "o-")
axes[2].set(xlabel="Anchor index", ylabel="Decision variable 1")

fig.tight_layout()
plt.show()
```

Neither plotting nor exporting requires a target solution or reevaluation.
Matplotlib is not a runtime dependency of IP-BCGA.

With `save_history=True`, use `ipbcga.ip.ordered_path(state.population)`
on a history or callback record to obtain that generation's ordered anchors.
A result may contain only the current solution when no admissible transition
was found. `path_feasible` reports the stored diagnostics, not global
optimality or a guarantee of progress. There is no target or required path
endpoint.

## Internals and research verification

The public `ipbcga.minimize` creates the fixed `IPBCGA` algorithm internally.
There is no need to instantiate generic GA components. The lower-level
driver remains available separately at `ipbcga.optimize.minimize` for
engine testing and research development.

- [Integration architecture and remaining verification](docs/integration.md)
- [Original main-call migration](docs/main_call.md)
- [Directed sorting and transition constraints](docs/step_constraints.md)
- [Unified survival and association](docs/survival.md)
- [Anchor-first parent selection](docs/selection.md)
- [Variation operator contracts](docs/variation.md)
- [Public API and initialization](docs/public_api.md)

This is an end-to-end runnable preview, not a validated reproduction of
published numerical results. Random streams differ from the historical
pymoo/global random generators; exact historical parameter/edge-case parity,
ranking interpretations, and reproducibility against original application
fixtures remain to be verified. Duplicate elimination, caching, mixed-variable
or general-integer/permutation encodings, and specialized repair are not
provided as automatic features. No convergence or global optimality claim is
made.

## Licensing and attribution

No pymoo implementation is copied or imported. The interface was informed by
the original research scripts and pymoo's documented interfaces. Before a
public GitHub release, the project owners must confirm authorship, copyright
ownership, the chosen license, and publication rights for the research
implementation and any third-party components. The dissertation citation is
based on its title page; a persistent public dissertation link or DOI can
be added when verified. The preview does not assign a license.
