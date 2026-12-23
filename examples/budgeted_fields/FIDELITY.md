# Does a coarse solve earn its place?

You have 40 new plate designs. Should you spend the same simulation budget
on fine training data alone, acquire a broader coarse set plus residuals, or
keep a cheap solve in the prediction loop? Compare against **raw coarse FEM**
before attributing any improvement to learning.

Use the environment described in [the first comparison](README.md). The code
requires the updated `agentfem_learning.reduced.KernelFieldRegressor` and
`agentfem_learning.neural_operators.CoarseFieldCorrector`. Keep one thread per
BLAS runtime for repeatable numerical replay and launch from this directory.
Each command prints a SHA-256 digest. Store it separately. A pin detects
changes to a local archive; it is not proof of authorship.

```sh
python fidelity_trial.py trial train
python fidelity_trial.py trial query  --pin <train-digest>
python fidelity_trial.py trial review --pin <query-digest>
python fidelity_trial.py trial replay --pin <review-digest>
```

- **train** generates 3 × (24 fine + 48 coarse) labels. Each seed uses a fresh
  pool. All models are frozen and both offline forecasts are sealed before
  a single query solve. The adapter pairs by parameter values, not array
  position. The residual target is the fine field minus its coarse counterpart.
- **query** computes only the 40 query-time coarse fields, not the references.
  These are explicitly paid inputs to online correction and the raw comparator.
  The same queries are used across all seeds. No response can enter fitting.
- **review** first recomputes and checks the candidates, then runs 40 fine
  references and 8 prespecified mesh checks. **replay** verifies the complete
  chain and recomputes the scores without calling a solver or writing files.
  Keep a fixed software and numerical environment for bitwise replay.

## Allocation

A separate calibration determines the credit ratio for this example: one
fine label costs 6 credits and a coarse label costs 1. Reprice before planning
a **new** study on other hardware; don't change prices after seeing scores.

| Method | Fine training | Coarse training | Coarse at query | Credits |
|---|---:|---:|---:|---:|
| Fine only | 24 | 0 | 0 | 144 |
| Offline residual | 16 | 48 | 0 | 144 |
| Online correction | 14 | 20 | 40 | 144 |
| Raw coarse comparator | 0 | 0 | 40 | 40 |

The first two methods use dimensionless design variables with equivalent-area
radii. The third conditions on the actual projected coarse stress field:
rank-8 POD trained on the 20 coarse rows, coefficients normalized by
1 MPa times the square root of the feature count, 14 paired residual targets.
One regularized Gaussian model predicts both stress and displacement
corrections. No optimizer or neural runtime is required. The number of
coarse solves **grows with requests**; equal credit only holds at 40.

## Read the results

Inspect `review.json` by group, seed and arm. `ratio` uses every registered
field and local threshold from the first comparison; a ratio ≤1 passes.
`wins` compares to the fine-only surrogate or raw coarse solver, **not** to
a full fine solve on the requested geometry. It requires all four mesh checks
per group, no fewer passing designs, a strictly lower median and no worse
worst-case ratio for each seed. Keep errors per design; a global average can
hide loss of accuracy on one ring. Ellipses are a withheld shape challenge,
not a new topology or an approved inference domain.

`query.json` holds the method-specific FEM charges. Also inspect
`train.json`, `query.json` and `review.json` for fit, inference, common
Campaign/assembly, testing and mesh refinement costs. Shared campaign batches
are **not** individual wall-time trials. Do not add the per-arm charges to
estimate actual work, confuse held-out labels with operational requests, or
report the residual kernel's time as online latency.

## Investigate failures without changing the comparison

Run these optional **post-hoc** checks with the same installed stack and
thread settings. Both begin by verifying the pinned review, fit from the
original training rows, make no new solver calls and leave the scores alone.
By default they print the report. Use `--out <new-file>` for a separate copy.

```sh
python sensitivity.py trial --pin <review-digest>
python admission.py trial --pin <review-digest>
```

- **Sensitivity:** check that the label weights reconstruct each frozen
  field. The sum of their absolute values measures worst-case amplification
  of bounded label errors at **fixed features**, not an estimate of the
  actual error. In the online arm, a changed coarse solve could change
  both the POD features and residual targets; this is not its full derivative.
  Compare the size of the proposed correction to the error it was supposed
  to remove and count how often it actually lowered stress L² error.
- **Admission:** requires core `learning.FieldSignature.output_bounds`.
  A physically nonnegative von Mises stress can be predicted negative even
  when the aggregate error is small. Check **both** FEM samples (including
  recovery) and forecasts. Invalid references stop the audit. Read
  `rejected_despite_accuracy` to find new violations among the original
  passes. Indices start at zero within each group. Signed displacements are
  unconstrained. A clean sample is not a statement about the whole domain.
  In a new review declare these limits **before** seeing results.

Related reading: [multifidelity survey](https://arxiv.org/abs/1806.10761),
[cost-aware multi-resolution learning](https://proceedings.mlr.press/v238/li24k.html)
and [multifidelity regression with scarce data](https://arxiv.org/abs/2403.08627).
These motivate the comparison; the coupon, budgets and acceptance conditions
are project choices, not published thresholds or reproduced algorithms.
