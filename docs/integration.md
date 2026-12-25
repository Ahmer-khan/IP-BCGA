# Standalone research integration

Version 0.1.0 implements the complete supplied execution pipeline. It
separates the public IP-BCGA interface from the reusable GA engine.

```
ipbcga/
  __init__.py           # User-facing exports
  api.py                # Fixed IPBCGA minimize facade
  optimize.py           # Internal generic GA driver
  algorithms/
    ip_bcga.py          # Fixed research algorithm composition
  core/
    problem.py
    population.py
    evaluator.py
    algorithm.py
    operator_ga.py
    termination.py
    result.py
    nondominated.py     # Ordinary constraint-space sorting
  operators/
    variation.py        # Continuous/binary and custom variation
  ip/
    preferences.py      # Base-objective-count preference validation
    scalarization.py    # ASF primitive on normalized objectives
    problem.py          # Automatic two-objective IP transformation
    normalization.py    # Bound-based min-max normalization
    step_constraints.py # Generic transition rule evaluation
    path_sorting.py     # Directed sorting and path diagnostics
    association.py     # Radial association and alpha roulette
    survival.py        # Unified feasible/infeasible survivor selection
    selection.py       # Anchor roulette and mating tournament
    sampling.py        # Uniform initialization including current solution
    path.py            # Ordered anchor extraction
    result.py          # PathResult with aligned decisions and evaluations
```

## Execution lifecycle

1. User supplies a base problem, feasible current solution, transition rules,
   and (for multiobjective problems) aspiration and preference vectors.
2. The facade constructs the bi-objective InnovationPathProblem and fixed
   IPBCGA algorithm with type-aware variation.
3. PathSampling initializes a bounded random population in the chosen
   encoding, placing the current solution at row zero.
4. The driver evaluates the batch once and survival checks original
   feasibility of the current solution from the stored evaluations, assigns
   ordered anchors through the directed sorter, and ranks/associates the
   remaining candidates.
5. PathSelection chooses weighted first-parent anchors and tournament
   partners; variation creates new trials; base evaluation and survival
   update the path and population.
6. The first generation or evaluation limit stops the run. Ordered path
   extraction retrieves the final anchor population's existing decisions,
   transformed objectives and original objectives with rule diagnostics.
   Neither objective vector is recalculated.

## User-facing versus internal interfaces

The public `ipbcga.minimize` takes a base Problem and IP settings. It does
not take a target vector or a selectable optimization algorithm. See
[public API](public_api.md).

The internal `ipbcga.optimize.minimize` remains the general ask/evaluate/tell
driver for testing and developer extensions. It accepts concrete Algorithm
objects and the generic termination interface. The earlier development-only
generic top-level minimize import is superseded by the fixed public API.

The application has independent original-solution constraints and
step/transition constraints. The engine aggregates base inequality and
equality residuals (in excess of equality tolerance); the step layer
retains rule-wise violations separately. Only crossover and mutation
are intended to be replaced for normal users, not research path selection,
ranking or survival.

## Remaining verification and release checklist

- The updated [ZDT1 validation](zdt1_v020_validation.md) completes 200 generations
  and 20,000 evaluations; it validates result alignment and minimum radial
  step feasibility. It does not establish parity with historical research
  runs. Prefer minimum-change inequalities over exact continuous equalities;
  see [recommended step constraints](step_constraints.md#recommended-formulation-a-minimum-change-inequality).

- Register original research fixtures with known decision vectors, seeds,
  anchor sequences, original objective evaluations and step violations.
  Compare results against the historical pymoo-based implementation.
- Confirm the explicitly documented ranking, stability, selection and
  directed-coordinate migration interpretations; see [survival](survival.md),
  [selection](selection.md), [transition constraints](step_constraints.md).
- Validate historical parameter settings for SBX/PM, two-point crossover
  and swap mutation, including duplicates and any specialized repair. The
  current defaults and RNG are standalone engineering choices pending parity
  checks. Sampling of binary variables is an extension of the supplied
  continuous sampler.
- Verify tests across the supported Python version matrix via GitHub Actions.
- The verified dissertation title-page citation is included in the README,
  CITATION.cff and CITATION.bib. Add a verified public dissertation link or
  DOI when available.
- Confirm software authorship, copyright ownership, chosen license, and
  rights to publish. No open-source license has been assumed. Publish/tag
  a verified research release only after review.

The example applications describe user-supplied problem evaluators, not
a bundled benchmark catalog. No target solution is used in optimization.
