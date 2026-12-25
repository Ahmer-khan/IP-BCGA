# Historical ZDT1 validation: inequality versus equality step constraints

These results describe versions 0.1.1–0.1.3. Version 0.2.0 changes both the
ASF reference normalization and partner tournament. See the
[current v0.2.0 validation](zdt1_v020_validation.md) for current results;
the historical reproduction code below must be run with v0.1.3.

This application-level benchmark illustrates why IP-BCGA recommends a
minimum-change inequality rather than an exact continuous step constraint.
It was executed against standalone IP-BCGA v0.1.1 (the algorithm is
unchanged in v0.1.2 and v0.1.3), not the historical pymoo implementation. The
[standard ZDT1 equations](https://pymoo.org/problems/multi/zdt.html) were
implemented in a user-supplied NumPy evaluator, with eight variables on
[0,1]. Neither a true Pareto front nor a target design was supplied to
the optimizer. The analytical Pareto front is plotted solely for comparison.

## Settings

| Parameter | Value |
| --- | --- |
| Original objectives, decision variables | 2, 8 |
| Current design | Eight zeros |
| Aspiration, weight vectors | [0,0], [0.5,0.5] |
| Alpha, population size | 0.4, 100 |
| Generations, evaluated candidates | 200, 20,000 |
| Minimum radial step | 0.1 |
| Seed | 1 (standalone NumPy random generator) |
| Variation | Default SBX and PM |
| Target | None |

## Reproduce the historical zero-current run (v0.1.3)

```python
import numpy as np
from ipbcga import Problem, MinimumRadialProgress, minimize

def zdt1(X):
    f1 = X[:, 0]
    g = 1 + 9 * np.mean(X[:, 1:], axis=1)
    return np.column_stack((f1, g * (1 - np.sqrt(f1 / g))))

base = Problem(n_var=8, n_obj=2, xl=0, xu=1, objective=zdt1)
res = minimize(
    base, current=np.zeros((1, 8)), z=[[0, 0]], w=[[0.5, 0.5]],
    alpha=0.4, pop_size=100, termination=("n_gen", 200), seed=1,
    step_constraints=MinimumRadialProgress(0.1),
)

print(res.X, res.F_ori, res.F_ip)
print(np.diff(res.F_ip[:, 1]))
assert res.path_feasible
assert np.all(np.diff(res.F_ip[:, 1]) >= 0.1)
```

The directed search approaches the lower boundary without restricting the
feasible step region to a narrow band.

| Anchor | Original f1 | Original f2 | IP f1 (ASF) | IP f2 (distance) | Radial increment |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 0.000000 | 1.000000 | 2.000000 | 0.000000 | — |
| A1 | 0.100017 | 0.683745 | 1.367491 | 0.100017 | 0.100016995 |
| A2 | 0.200020 | 0.552764 | 1.105528 | 0.200020 | 0.100002989 |
| A3 | 0.300020 | 0.452259 | 0.904518 | 0.300020 | 0.100000058 |
| A4 | 0.399376 | 0.388168 | 0.798752 | 0.400027 | 0.100006759 |

All four increments satisfy the inequality. Their greatest deviation from
the lower boundary is approximately 0.000017. The first four anchors
(including A0) lie on the analytical ZDT1 front to numerical precision;
the last lies slightly above it (vertical original-objective gap 0.02013).
The final result is an innovation path, not an approximation of the
entire original Pareto front.

![ZDT1 final innovation path in original and transformed objective spaces](figures/zdt1_final_path.png)

## Why equality is discouraged for continuous steps

For this diagnostic comparison only, a custom rule used
`diff = f_p[1] - f_a[1]`,
`CV = 0.1 - diff`, and `SCV = abs(CV)` through
`StepConstraints(rule, tolerance=...)`. All settings and the seed were
unchanged. The variants are not recommendations for continuous search.

| Step rule | Allowed increments | Anchors (incl. current) | Transitions | Observed increment range |
| --- | --- | ---: | ---: | --- |
| Minimum inequality (recommended) | >= 0.1 | 5 | 4 | 0.100000058–0.100016995 |
| Equality, tolerance 0.005 | 0.095 to 0.105 | 5 | 4 | 0.095000049–0.095023198 |
| Equality, tolerance 0.0001 | 0.0999 to 0.1001 | 2 | 1 | 0.099908981 |
| Strict equality | Exactly 0.1 | 1 | 0 | — |

Each run used exactly 20,000 evaluations. The strict equality run retained
only the feasible current solution; this means no valid transition was
found, not that the current solution was infeasible. The loose equality
band progressed, but its increments concentrated near the *lower* band
edge rather than the desired 0.1. The tighter band substantially restricted
path extension in this run.

These results are consistent with the intended boundary-seeking behavior
of directed domination and the recommendation to use a minimum-change
inequality. They are not a proof of convergence or a statistical claim
across seeds or problem families. Exact cardinality constraints can still
be necessary in discrete applications. See [step-constraint guidance](step_constraints.md).

The complete standalone regression suite passed (108 tests), and two
minimum-step executions reproduced identical decision and objective arrays.
Numerical equivalence to the user's historical pymoo implementation remains
to be checked against that implementation's outputs.

## Nonzero current solution

A second minimum-inequality run changes only the starting design:

```python
curr_sol = np.zeros((1, 8))
curr_sol[0, :4] = [0.5, 0.51, 0.002, 0.001]

res = minimize(
    base, current=curr_sol, z=[[0, 0]], w=[[0.5, 0.5]],
    alpha=0.4, pop_size=100, termination=("n_gen", 200), seed=1,
    step_constraints=MinimumRadialProgress(0.1),
)
```

In version 0.1.3, the IP transformation uses unnormalized original objectives in ASF. The performance coordinate is
`max((F_ori-z)/w)` (or the sole original objective in a single-objective
problem). The difference objective F_D(x) is the norm of the difference
between the bounds-normalized candidate and bounds-normalized **fixed current
solution**. Because ZDT1 coordinates are bounded by [0,1], this simplifies
to `np.linalg.norm(X-curr_sol, axis=1)`. The initial IP objective vector is
approximately [1.497291, 0], even though the initial decision vector is
nonzero.

| Anchor | Original f1 | Original f2 | IP f1 (ASF) | IP f2 (F_D) | Increment in F_D |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 0.500000 | 0.748646 | 1.497291 | 0.000000 | — |
| A1 | 0.572665 | 0.619925 | 1.239849 | 0.100063 | 0.10006300 |
| A2 | 0.535104 | 0.536192 | 1.072384 | 0.200065 | 0.10000205 |
| A3 | 0.485210 | 0.485190 | 0.970419 | 0.300306 | 0.10024109 |
| A4 | 0.438194 | 0.438186 | 0.876389 | 0.400335 | 0.10002893 |
| A5 | 0.392462 | 0.392427 | 0.784925 | 0.500376 | 0.10004103 |

There are six anchors, five feasible transitions, and 20,000 evaluated
candidates. The radial increments range from 0.1000020454 to 0.1002410937;
the final original objective vector is slightly above the analytical ZDT1
front (vertical gap 0.0188953). Improvement in ASF, not simultaneous
monotonic improvement in every original objective, is the IP performance
objective: the first transition increases original f1 while decreasing the
scalarized performance objective.

![ZDT1 final path from a nonzero current solution](figures/zdt1_nonzero_current_path.png)

Both plot panels use their respective first objective on the horizontal axis
and second objective on the vertical axis. In the IPP panel the original
ZDT1 front may also be mapped through the IP transformation as a visual
reference; this mapped curve is not necessarily the IPP Pareto front and
is not used during optimization. No target solution is supplied.

The nonzero-current run includes independent checks against the formula
for each anchor, the exact initial design, the evaluation budget and all
step inequalities. A repeat on v0.1.3 matched the v0.1.2 decision vectors,
objective vectors, increments and diagnostics exactly. All 109 tests passed
(including the added nonzero-current transformation test). This does not
establish numerical parity with historical pymoo.
