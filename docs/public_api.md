# Public IP-BCGA API, initialization and results

Version 0.1.0 connects the supplied research pipeline to the public
`ipbcga.minimize` function. It accepts the original base problem and builds
the two-objective InnovationPathProblem internally. Sampling, selection,
directed ranking, association, survival and path extraction are intrinsic.
Crossover and mutation are optional independent user extensions.

## PathSampling migration

The supplied real-valued sampler draws uniform random values in [0,1),
scales by the variable bounds, and replaces the first population row with
the current solution. This formula and row placement are preserved, using
the engine's NumPy Generator rather than global np.random state. All problems
in this package have finite bounds, so the original unbounded branch is
unnecessary.

For binary problems the same sampling contract is extended to draw valid
0/1 values uniformly per variable, respecting fixed bounds; then row
zero is replaced by the current solution. This is an explicit extension,
since the supplied original sampler was continuous. The binary scheme does
not enforce application-specific constraints or an exact number of bits;
feasibility of other samples is not required.

The current solution supplied by the user must satisfy the original problem
constraints. The sampler does not evaluate any decisions. The evaluator
processes the initial batch, including the current solution, exactly once
per evaluated row. Survival checks that a feasible current solution was
present in the already evaluated pool and retains it at anchor order zero.
For an infeasible current solution, the run raises a clear error; the
initial batch may already have been evaluated. An evaluation cap of one
is handled by a one-row sample containing only the current solution.

## Termination

The user confirmed that no special InnovationPathTermination is needed.
Use `Termination(n_gen=100, n_eval=10000)`, either limit alone, or the
tuple `("n_gen", 100)` or `("n_eval", 10000)`. If both limits are defined,
whichever is reached first stops the run. Generation 1 evaluates the
initial population; all candidate evaluations count, including duplicate
decisions if generated. The final batch is truncated to the remaining
evaluation budget. When no termination is given, the default is 100
generations.

## Results: aligned decisions and both objective matrices

The final surviving path is extracted from the last population's
`is_anchor` and `anchor_order` metadata, not by ordinary nondominated
sorting. Its row order is exactly the rank-zero path order. The public
`PathResult` exposes these already evaluated arrays:

- X: (k, n_var) decision path in original variable coordinates (not normalized).
  Row i corresponds to row i in both objective matrices.
- F_ip / F: (k, 2) transformed IPP objectives.
- F_ori: (k, n_obj) original objective evaluations, including single-objective
  problems where the second dimension is one.
- F_normalized: (k, n_obj) normalized original objective vectors, or None
  for a single objective.
- objective_scales: (1, n_obj) fixed distances from original current
  objectives to original aspirations (zero gaps use the first batch
  fallback), or None for a single objective.
- normalized_aspiration: the zero vector (1, n_obj), or None for a single
  objective. The public input z is always in original objective units.
- G, H, CV: base constraint diagnostics for the same rows.
- step_residuals, step_violations: (k, n_rules), row zero is a sentinel
  of zero because the origin is not a transition.
- transition_feasible: boolean (k-1,) for actual consecutive transitions.
- path_feasible: all base and stored transition constraints satisfied,
  including the step-rule tolerance; a zero-step path is feasible when the
  current design is feasible.
- n_steps: k-1.
- path and opt: the evaluated ordered anchor Population.
- pop: the whole final population.
- history (if enabled): per-generation iteration records.
- n_gen, n_eval, seed and exec_time: run counters and timing.

No extra base evaluations or step recalculations are performed when these
results are accessed. This returns the algorithm's ordered path candidates
and their diagnostics; a feasibility/status accessor does not delete or
modify path anchors, find an external target, or claim a global optimum.
With an impossible step rule the result may contain only the current
solution. For analysis outside the optimizer, save the aligned matrices
with `np.savez("innovation_path.npz", X=result.X, F_ip=result.F_ip, F_ori=result.F_ori)`.
Use the first IP objective (ASF or the sole original objective) as the
horizontal coordinate, and the difference objective F_D(x) as the vertical
coordinate. F_D(x) is the normalized Euclidean distance to the fixed
starting design, not to zero and not to the immediately previous anchor:

```python
import matplotlib.pyplot as plt

plt.plot(result.F_ip[:, 0], result.F_ip[:, 1], "o-")
plt.xlabel("ASF or original single objective")
plt.ylabel(r"$F_D(x)$")
```

The README includes complete plotting examples.

To recover a history path use:

```python
from ipbcga.ip import ordered_path

path = ordered_path(result.history[-1].population)
X = path.X
F_ip = path.F
F_ori = path.get("F_ori")
```

The lower-level generic minimize driver remains `ipbcga.optimize.minimize`.
The public name `ipbcga.minimize` now always runs IP-BCGA; this supersedes the
development-only generic top-level import present in earlier checkpoints.

## What is not yet verified

All research components provided so far are wired together. The release
still needs numerical regression against the original pymoo-based
implementation, confirmation of recorded ranking/tournament ambiguities and
binary operator probabilities, licensing and publication authorization. The
dissertation citation is included in the root citation files. No hidden target
is used. The sample applications are only examples of a user-supplied
problem; a benchmark library is not provided.
