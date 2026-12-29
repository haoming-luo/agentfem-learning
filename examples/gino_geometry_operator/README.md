# GINO across registered geometries

This example solves steady heat transfer with AgentFEM on rectangular plates
of different width, samples named source and temperature fields at registered
physical coordinates, and trains one official NeuralOperator GINO through the
ordinary `model.step(...)` lifecycle. Heat-source samples and temperature
queries are separate coordinate sets; the query test increases output-query
resolution without changing the trained model.

Training and validation widths are disjoint. The resulting
`geometry_transfer` claim therefore concerns unseen deformations of one
registered rectangular topology. A separate known-width test changes only the
query set and records `output_query_transfer`. An independent separable-solution
check compares predicted temperature with the analytical Dirichlet heat
solution. None of these is evidence for new topology classes.

```bash
python examples/gino_geometry_operator/case.py \
  --output outputs/gino_geometry_operator \
  --smoke
```

This example defaults to CPU for repeatable comparisons. Choose
`--device auto`, `--device mps` or `--device cuda` explicitly for a separate
experiment. Report the resolved device from `metadata.training.device`.
Do not pool runs from different backends or older, unlabelled field definitions.

The output keeps all three scientific partitions, reloadable tensor-only GINO
state, training ledger, held-out point fields, geometry transform and a normal
AgentFEM `result.json`. The smoke mode is a workflow check; promotion requires
the full run plus the independent checks listed in
[`docs/gino_provider_contract.md`](../../docs/gino_provider_contract.md).

For full training, baseline comparison and guarded FEM replay, follow
[the deployment example](../../docs/deployment.md). Smoke runs are not
expected to qualify for deployment.

Use a fresh directory for every run. A completed smoke command exits zero
for execution only. A full run exits nonzero if the scientific checks fail
and keeps the rejected result. To study sensitivity to neighbor cutoffs,
repeat both seeds 2026 and 2027 with `--smooth-output`; this changes the
decoder weighting to half-cosine without changing its radius. Report all
seeds and keep the original thresholds. The original query test becomes
a development diagnostic when used to compare such variants.

## Compare frozen runs

Use the paired core with `ScientificFieldDataset.sample_fingerprint`.
Supply four full runs, including any that failed the scientific gate:

```bash
python examples/gino_geometry_operator/confirmation.py \
  outputs/hard2026 outputs/hard2027 outputs/smooth2026 outputs/smooth2027 \
  --output confirmation.json
```

The comparison checks all three full partition fingerprints per run,
then compares ordered samples, contracts, loads and common training options
across runs. Only accepted models are loaded. Each of 12 new widths and two
loads is evaluated on 6×6 and 9×9 query grids against both FEM and the
exact temperature **rise**. The FEM discretization remains 16×16. Report
global and worst-case relative L² separately. A registered-grid interpolant
uses six training solutions at one load. Its proportional scaling and the
scaled GINO diagnostic require linearity and homogeneous rise boundaries.

For a separate diagnostic, add two more roots trained with
`--input-radius 1.5 --smooth-output` (same seeds), use `--follow-up`
and a new output path. This uses another 12 widths. A radius above √2
removes encoder neighborhood changes in the normalized square at the cost
of dense connectivity; use only on this small example. Neither comparison
changes the deployment gate. Do not treat repeated runs as fresh holdouts.

For a larger predeclared sweep pass e.g. `--seeds 2026 2027 2028` and
provide every seed × variant combination (nine directories with
`--follow-up`). Declare the seed set before training. Missing, duplicate
or extra runs are errors. Rejected fits remain listed but are never deployed.


## Independent field review

Use the default unrefined CPU case, AgentFEM 0.6.2, Learning 0.1.2 and a trusted
seal for `training/result.json`. Do not supply a different run's seal.
Only accepted training records with the new source contract can enter.

```bash
python examples/gino_geometry_operator/review.py outputs/plates outputs/review --seal TRAINING_SEAL
```

This is a new **task**, not a copy of the training check. Predict a 7×7
temperature-rise field from a 6×6 sinusoidal source field at 110 kW/m³.
The competitor uses linear interpolation on the same training solutions,
normalized by the known load proportionality and padded with zero rise on
the boundary. Reserve the original and replay widths, including their
validation and test geometries. The training input pins are exclusion
requests at the review layout; the actual fit partitions are pinned
separately. The 37 other widths use a fixed draw: six select by worst
relative L² error, 19 calibrate at 90% coverage, 12 confirm the frozen
winner against the analytical solution. No retraining or second choice.
A repeat is regression testing, not new independent evidence.

A failed confirmation returns a nonzero exit status and still preserves
evidence in `result.json`. A 25% error limit and a 90% empirical coverage
target are **different** checks. Passing the first does not imply the
second. Only a confirmed live winner may run the four service requests.
This local drill allows one analytical reference fallback, no FEM calls;
direct answers are audited separately. The controller is not a publisher.

For completed confirmations, give a reviewer only the two answer folders,
their independently trusted fingerprints and `review_protocol.py`, not the
checkpoint. The following requires the paired core, not the trainer.

```bash
python examples/gino_geometry_operator/review_protocol.py outputs/review \
  --gino GINO_DATASET_FINGERPRINT --linear LINEAR_DATASET_FINGERPRINT
```

The method is exact-request replay. Compare decisions and scores, not
evaluation IDs: a submission and a live model are different objects.
A submission never becomes deployable. No confidentiality or blind
evaluation is implied by a public analytical reference.
