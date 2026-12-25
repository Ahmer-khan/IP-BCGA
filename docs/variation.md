# Decision variables and customizable genetic operators

IP-BCGA owns path construction, path-based parent selection, ranking,
association and survival. Crossover and mutation are independently replaceable
application-facing extension points. No pymoo classes are required.

## Declaring the variable type

```python
from ipbcga import Problem

base = Problem(
    n_var=20,
    n_obj=1,
    xl=0,
    xu=1,
    variable_type="binary",
    objective=lambda X: 21-X.sum(axis=1),
)
```

The default variable type is `"continuous"`, including real variables whose
bounds are 0 and 1. Do not infer encoding from bounds. A binary problem has
0/1 bounds, and equal lower and upper bounds can fix individual bits. Both
initial and subsequently generated binary decisions must be exactly 0 or 1.
The package passes these decisions to application evaluators as integer
arrays, not rounded real values. The IP transformation retains the declared
type and the original bounds. Normalized decision-space distance is unchanged;
for binary decisions it is the square root of the number of differing bits
when the mutable variables have bounds 0 and 1.

This milestone supports homogeneous continuous or binary problem encodings.
Mixed-variable, general integer and permutation encodings are not yet
supported as separate problem types.

## Default operators and their parameters

| Declared type | Default crossover | Default mutation |
| --- | --- | --- |
| continuous | SBX(eta=15, prob=0.9, prob_var=0.5) | PM(eta=20, prob=0.9, prob_var=None) |
| binary | TwoPointCrossover(prob=0.9) | SwapMutation(prob=0.9) |

The continuous parameter settings are unchanged from the earlier foundation;
PM's default per-coordinate probability is min(0.5, 1/n_var).
Crossover probability is per mating. Mutation probability is per offspring.

The binary crossover exchanges the segment between two randomly selected
distinct interior cut boundaries, producing two children. For exactly two bits
it falls back to one-point crossover. For one bit it returns unchanged copies.
Fixed bits remain fixed since both parents have the same value there.

Binary swap mutation selects one mutable zero and one mutable one uniformly
and exchanges their values once per selected offspring. This preserves the
number of ones in that offspring, avoids ineffective swaps of identical bits,
and respects fixed bits. If there is no eligible pair (e.g. all mutable bits
are zero), the row is unchanged. Two-point crossover does **not** guarantee
that each child's number of ones matches its parents; swap mutation preserves
the post-crossover count, not an application-specific desired count.
Original problem constraints and transition constraints are still evaluated
by their respective mechanisms. Neither built-in variation operator
automatically enforces application feasibility or a fixed number of additions.
For exact-count applications use custom variation that maintains the relevant
invariant, or supply an appropriate repair inside the custom operator.

The user specified the four operator families but did not specify binary
probabilities or the precise within-swap sampling convention. The binary
defaults (0.9 per mating/offspring, one effective zero-one exchange after
a successful mutation draw) are provisional engineering choices. Compare
them and the previous continuous settings to the research implementation
before claiming exact algorithm replication.

## Configuring built-in operators

All four built-ins are importable from either `ipbcga` or `ipbcga.operators`.

```python
from ipbcga import TwoPointCrossover, SwapMutation

crossover = TwoPointCrossover(prob=0.85)
mutation = SwapMutation(prob=0.1)
```

The current developer-facing engine accepts the keyword arguments
`crossover` and `mutation` on `OperatorGA`. An omitted argument or `None`
selects the corresponding type-aware default at run setup. A custom operator
can replace either one without affecting the other. The application-facing fixed-IP-BCGA `minimize` function accepts the same
two optional keyword arguments and forwards them to the engine.

## Custom operator interface

Any callable function or object implementing `__call__` is accepted. Optional
`Crossover` and `Mutation` typing protocols are available for type annotation,
but subclassing is not required.

The active problem is the transformed IP problem during IP-BCGA runs, with
the original decision variables, bounds and variable type. The original
base problem is available as `problem.base` there. Variation operators must
not call the evaluator to make uncounted application evaluations: optimization
evaluation accounting is handled by the engine.

### Crossover

`crossover(problem, parents, rng)`

- `parents`: array with shape `(n_matings, 2, n_var)`.
- Return: array with shape `(2*n_matings, n_var)`, pair-major, with two
  children for each mating.
- `rng`: the run's NumPy random generator.

For example, a custom uniform binary crossover:

```python
import numpy as np

class UniformCrossover:
    def __call__(self, problem, parents, rng):
        mask = rng.random((len(parents), problem.n_var)) < 0.5
        child_a = np.where(mask, parents[:, 0], parents[:, 1])
        child_b = np.where(mask, parents[:, 1], parents[:, 0])
        return np.stack((child_a, child_b), axis=1).reshape(-1, problem.n_var)
```

### Mutation

`mutation(problem, X, rng)`

- `X`: crossover output with shape `(n_children, n_var)`.
- Return: a matrix of exactly the same shape.
- `rng`: the same run generator.

For example, a custom bit-flip mutation (unlike swap, this can change
the number of ones):

```python
class BitFlipMutation:
    def __init__(self, probability=0.1):
        if not 0 <= probability <= 1:
            raise ValueError("probability must be in [0, 1]")
        self.probability = probability

    def __call__(self, problem, X, rng):
        Y = X.copy()
        mutable = problem.xl != problem.xu
        flip = (rng.random(Y.shape) < self.probability) & mutable
        Y[flip] = 1-Y[flip]
        return Y
```

The engine validates shape, bounds, finiteness and binary encoding after each
operator. A violation raises a descriptive error rather than silently clipping
or rounding custom operator outputs. A user-provided operator is accountable
for its output validity. The final odd-numbered offspring request is handled
by generating complete mating pairs, then truncating only the valid children
to the remaining evaluation budget. User callbacks are encouraged to use the
provided RNG for reproducibility and return exactly two children per mating.
Callable objects are deep-copied along with the algorithm for each run; they
should support deepcopy. Functions which close over mutable state are
responsible for managing that state.

```python
# Public fixed-IP-BCGA interface with a user-defined binary problem.
from ipbcga import minimize

result = minimize(
    problem=base_problem,
    current=x_current,
    step_constraints=rules,
    pop_size=100,
    crossover=UniformCrossover(),
    mutation=BitFlipMutation(probability=0.1),
)
```

Replacing these operators does not replace the IP-specific path sorting,
association, selection, survival or termination.
