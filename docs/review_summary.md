# Show the outcome without sending the project

A partner sends predictions, not a model. You run the [reviewer
workflow](../examples/field_review_kit) on your own machine. The partner
wants to know whether the **test** passed, not where you store a dataset
or which specimens the lab measured.

Use AgentFEM 0.6.2 or a compatible build providing
`provenance.read_verified_manifest` and `learning.field_review_summary`.
Nothing is uploaded. The command prints one JSON line and makes no project
files. Torch, DOLFINx and MPI are not needed. SciPy is optional unless
checking an evaluation with an explicit statistical confidence requirement.

## Keep two local pins

At confirmation, save the reviewer's result seal and the
`evaluation_id` **separately from the archive**. The original starter
prints the seal only. With that trusted seal and your own freshly generated
result, this is how to read the evaluation ID once, locally:

```python
from agentfem import provenance

record = provenance.read_verified_manifest("checked/result.json", expected_seal=seal)
evaluation = record["metadata"]["field_evaluation"]["evaluation_id"]
```

For later inspection, use those stored values instead of deriving both
from whatever file is presented for review. A seal alone does not prove
authorship. This reads every registered artifact. Only open trusted local
manifests produced by the reviewer, never an arbitrary sender's manifest.

In the shell, set `review_seal` and `review_evaluation` to your recorded pins.

```sh
python -m agentfem_learning.review checked/result.json \
  --seal "$review_seal" --evaluation "$review_evaluation"
```

For another project use `--entry <name>` for a different direct evaluation
key under `metadata`. For nested evidence select the correct record in
your local Python workflow instead:

```python
from agentfem import learning

summary = learning.field_review_summary(
    record["metadata"]["field_evaluation"], expected_evaluation=evaluation
)
```

## Read the decision

- Exit **0**: `passed`. Exit **3**: `test_failed`, still a valid review.
  Always report the scope: `submitted_answers_only` covers the selected
  archive of answers, while `callable` describes a reviewed predictor.
  Neither establishes that a model is currently authorized.
- Exit **2**: missing feature, dependency, invalid request or incomplete
  evidence. Only a short error code goes to stderr. Inspect the original
  data locally. A frozen plan, early rejection or missing partition
  commitment does **not** count as a completed test.
- Group counts use distinct specimens, not time steps or query points.
  `worst_error_to_limit` is dimensionless; a value of 0.6 means the
  largest monitored error used 60% of its allowed tolerance, **not**
  that the field error was 60%. `outside_limits` counts hard failures.
  `outside_bound` counts misses of the statistical bound. These can
  overlap; do not add them. The latter determines observed coverage.

For a pinned **operating cohort**, supply `--run` instead of
`--evaluation`. Use the independent run ID and result seal from the
[active study](../examples/model_releases/README.md):

```sh
python -m agentfem_learning.review pilot/result.json --seal "$SEAL" --run "$RUN"
```

The field-run preview checks the historical release and request ledger.
It returns 0 for a complete cohort with all direct checks resolved and
no misses, 3 for `needs_review`, or 2 for invalid evidence. A complete
all-reference cohort still has zero direct predictions. This does not
recompute fields or authorize additional work.

Share only a manually approved summary. Its fixed fields exclude names,
IDs, file paths, free text, arrays, per-group scores and digests. This is
[data minimization](https://www.w3.org/TR/privacy-principles/#data-minimization),
not anonymization. Counts, scores and comparisons between releases can
still identify a small group. Keep the full [provenance](https://www.w3.org/TR/prov-dm/)
and evidence on the reviewer's machine. Do not use a detached summary to
activate a model, rerun a solver or make claims about unseen conditions.
