# IP-BCGA v0.2.0: normalized ASF and rank-first validation

Version 0.2.0 implements the research owner's confirmed rank-first mating
tournament and fixed objective scaling from original aspiration and current
objective values. Earlier ZDT1 results used raw ASF and association-first
parent selection, so their IP values are not directly comparable.

## Reproduction

The standalone evaluator uses the standard ZDT1 equations; there is no
pymoo dependency, target design or Pareto-front input to the optimizer.

```python
import numpy as np
from ipbcga import Problem, MinimumRadialProgress, minimize

def zdt1(X):
    f1 = X[:, 0]
    g = 1 + 9 * X[:, 1:].mean(axis=1)
    return np.column_stack((f1, g * (1 - np.sqrt(f1 / g))))

problem = Problem(8, 2, xl=0, xu=1, objective=zdt1)
curr = np.zeros((1, 8))
curr[0, :4] = [0.5, 0.51, 0.002, 0.001]  # omit to reproduce zero current
res = minimize(problem, current=curr, z=[[0, 0]], w=[[.5, .5]],
               alpha=.4, pressure=5, pop_size=100,
               step_constraints=MinimumRadialProgress(.1),
               termination=("n_gen", 200), seed=1)
print(res.X, res.F_ori, res.F_ip)
print(res.objective_scales, res.normalized_aspiration, res.F_normalized)
assert res.path_feasible
assert np.all(np.diff(res.F_ip[:, 1]) >= .1)
```

Aspiration z is supplied in original units. For the nonzero starting
solution the original objectives are (0.5, 0.7486456828129097), so the
fixed objective scales are (0.5, 0.7486456828129097). Its normalized
objectives are (1,1), the normalized aspiration is (0,0), and the initial
ASF equals 2 for equal weights. For the all-zero starting solution the
first current-to-aspiration gap is zero, so its scale is the maximum
observed first-objective gap in the initial evaluated population
(0.9916861960144647); the second scale is 1.

| Run | Anchors | Transitions | Final original objectives | Final IP objectives | Minimum / maximum radial increment |
| --- | ---: | ---: | --- | --- | --- |
| Zero current | 5 | 4 | (0.398275, 0.402145) | (0.804290, 0.400042) | 0.100005678 / 0.100017985 |
| Nonzero current | 6 | 5 | (0.322539, 0.464150) | (1.290154, 0.507364) | 0.100009167 / 0.105958169 |

Both runs used exactly 20,000 evaluated candidates with pressure=5,
population=100, alpha=.4, and 200 generations. All transitions satisfy the
minimum radial step inequality. The nonzero run's steps are not exactly
equal to delta, as expected for an inequality; one increment exceeds the
boundary by approximately 0.00596.

### Nonzero current path

![Nonzero-current ZDT1 path plotted with normalized ASF horizontally and F_D vertically](figures/zdt1_v020_nonzero.png)

### Zero current path

![Zero-current ZDT1 path with initialized fallback scale](figures/zdt1_v020_zero.png)

On both figures, the original ZDT1 Pareto front is a visualization reference;
its mapping is not necessarily the transformed IP Pareto front. The
independent checks confirmed original objective evaluations, normalized
ASF, fixed-current Euclidean distances, anchor order, evaluation budget,
and feasible steps. Final anchors are slightly above the original
Pareto front (vertical gaps 0.0320752 and 0.0332354, respectively).
These are functional one-seed validations, not claims of convergence,
global optimality or equivalence to the historical pymoo implementation.
