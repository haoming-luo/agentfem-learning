# From a finite-element campaign to a reviewed prediction

Use the [rod study](../examples/model_releases/active.py) as a template.
It uses AgentFEM 0.6.2, AgentFEM-Learning 0.1.2 and DOLFINx. No
Torch dependency. For interpolating known cases or checking a submitted
table, start instead with [the smaller examples](../README.md#choose-a-workflow).

## What belongs to the project?

- Choose **which cases are independent**. Reserve complete specimens or
  geometries with `group_axes` before any training. Do not split probes
  from one case into separate partitions.
- Own the solver, units, mesh and recovery rule, physical inputs, regional
  limits and loaders. Encode all parameters that can affect the solution.
- Provide trusted local fitters: `fit(training_dataset) -> FieldPredictor`.
  Bind one physical signature with a revision identifying the actual fit
  and recipe, not just the class. A new architecture does not require a
  new Step or a change to the core. Do not run untrusted authors' fitters;
  [exchange submitted answers](../examples/field_review_kit) instead.

## One additional batch

```python
from agentfem_learning.workbench import FieldStudy

study = FieldStudy(
    pool, adapter, encode_inputs, {"baseline": fit_simple, "mine": fit_mine},
    validation=validation_ids, calibration=calibration_ids, test=test_ids,
    group_axes=("geometry",),
)
initial = study.fit(adapter.assemble(initial_report))
plan = initial.propose(budget=4, maximum_candidates=4, batch_size=32)
print(plan.summary())  # no solver calls
```

The pool is a bound Campaign plan, including observed, reserved, pending
and candidate cases. `encode_inputs(cases)` returns named arrays in case
order. Use `disagreement=False` for coverage alone. The ensemble score
is not an error bound. It scales each case independently, then combines
distance, candidate price and disagreement. A ranking can change with
numerically different predictions; archive the plan, model revisions
and inputs. No global budget is inferred. Deduct prior reservations,
pass `pending_ids` and specify integer `costs` for all eligible cases
if they are not unit cost. The project owns cumulative approval.

```python
updated = initial.refine(campaign, plan, expected_plan=approved_id,
                         output_directory=addition_dir)
review = {
    "validation": validation_fields, "load_calibration": calibration_fields,
    "limits": {"rise": {"worst_l2": 0.002, "peak_relative": 0.002}},
    "objective": ("rise", "worst_l2"), "coverage": 0.90,
}
frozen = updated.evaluate(**review)
if frozen["status"] == "frozen":
    # Keep this pin separately before opening a fresh confirmation partition.
    final = updated.evaluate(**review, expected_plan=frozen["plan_id"],
                             load_test=confirmation_fields)
```

A refinement returns new fits and checks the signature. It cannot undo
already spent compute if fitting fails. Review loaders take ordered cases
and return output arrays, not case IDs. Only trusted project code should
hold the labels. An exact request-ID check before acquisition catches
encoded aliases across groups; the core also checks numerical identity
across partitions at review. Semantic duplicates still require grouping.
Review is a two-call protocol, not access control or a one-shot token.
Retire used tests. An accepted run never automatically promotes a model.

## Repeated acquisition

Use the [two-resolution example](../examples/model_releases/multifidelity.py)
for a complete run. The public single-batch API above remains stateless.
For multiple batches, use a new directory once:

```python
from agentfem_learning.acquisitions import AcquisitionLedger

ledger = AcquisitionLedger.create("labels", initial, budget=8)
proposal = ledger.propose(initial, maximum_candidates=2)
print(ledger.identity, proposal.summary())
# After separate approval of this non-empty batch:
updated = ledger.refine(initial, campaign, proposal, expected_plan=approved_id)
print(ledger.summary()["remaining"])
```

The budget is for **additional fine labels**. Defaults to one credit per
case; pass `costs` for every pool ID at creation for unequal integer prices.
Keep the original dataset and ledger identity separately. A proposal binds
one ledger and candidate set; request a new one after each fit. A process
resuming later uses:

```python
ledger = AcquisitionLedger("labels", saved_identity)
updated = study.fit(ledger.restore(study, seed_dataset))
```

SQLite serializes the debit before launching the local campaign. Successful
rounds write only new labels plus the campaign outputs. Restore verifies each
delta and reconstructed training fingerprint. A failed fit can be retried
without buying labels again. Failed solves stay charged and excluded. If a
worker died during acquisition, inspect the campaign first. Only after it
has stopped, `ledger.abandon(expected_plan=approved_id)` closes the pending
debit **without** a refund or importing partial labels. Use a trusted local
directory, not a shared network drive or copied ledgers as parallel budgets.
This is neither a scheduler nor a tamper-proof accounting system.

## Learning from two fidelities

Pass a `MultiFidelityFitter` from `agentfem_learning.multifidelity` directly
as one entry in `FieldStudy.fitters`, alongside a fine-only baseline:

```python
corrected = MultiFidelityFitter(
    coarse_dataset, fit_coarse, fit_delta,
    assumption="Same specimens, loads, coordinates and probe convention.",
)
```

Use a nested design with a coarse label for every eligible fine case.
Coarse rows map by physical parameters, not by row order or campaign ID.
The study reserves groups at both resolutions and discloses coarse-only
training inputs at review. Both recipes return bound predictors with the
same physical output names. For output `u`, fit the correction on
`delta_u` (fine minus **observed** coarse), without absolute output bounds.
Online the two **fitted** fields are added, so errors in both matter.
Unlike `CoarseFieldCorrector`, this needs no new coarse solve. Review
the sum; there is no guarantee it beats the fine-only baseline.

## After confirmation

Use core `ModelReleases`, a dedicated `SolveBudget` and checks owned by the
project. [Run the example](../examples/model_releases/README.md) for a local
recovery drill and a separate cost trial. `assess_field_cost` reads a
pinned field run and refuses to price incomplete or unchecked work. For
identical sequential batches with positive savings it estimates
`ceil(preparation / (baseline - online))`. Include failed attempts, data
generation, training and review; time the complete online path with direct
checks and reference solves. Supply baseline times for **the same request
IDs**. This is not a proof of timing integrity, forecast under shift,
or a throughput model for concurrent jobs. The CLI
[preview](review_summary.md) exports counts, not project contents.

`audit_field_trials(trials, expected_runs=pins, preparation_seconds=seconds)`
requires at least three distinct pinned runs. Each trial contains the core
field record, measured online wall seconds and a request-to-baseline-seconds
mapping. Verify the enclosing manifests separately. Compare like-for-like
releases, workloads, checks and routing only. Mixed savings have no single
payback estimate. For positive savings in every repeat, use the smallest
observed saving to estimate payback. The speedup range is descriptive, not
a confidence interval. For a prespecified IID cohort only, use
`iid_confidence` for the core's simultaneous binomial miss bounds. Repeated
timings never increase the statistical sample size.

Design references: [grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data),
[calibration for neural operator predictions](https://arxiv.org/abs/2402.01960)
and [benchmark repetition](https://doi.org/10.1145/2464157.2464160).
The implementation uses AgentFEM's own grouped review, not a claim of
equivalence to the published methods.
