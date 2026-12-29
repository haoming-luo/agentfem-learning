# From a finite-element campaign to a reviewed prediction

Use the [rod study](../examples/model_releases/active.py) as a template.
It uses AgentFEM 0.6.2, the development Learning wheel, and DOLFINx. No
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

Design references: [grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data),
[calibration for neural operator predictions](https://arxiv.org/abs/2402.01960)
and [benchmark repetition](https://doi.org/10.1145/2464157.2464160).
The implementation uses AgentFEM's own grouped review, not a claim of
equivalence to the published methods.
