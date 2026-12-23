# From a campaign to a checked field prediction

For a small model lifecycle rehearsal first try
[two releases of a conduction surrogate](../examples/model_releases).
It uses a local project controller and a confirmed field review. An operator
checkpoint that loads successfully is not itself permission to deploy it.

Use paired development wheels with the neuraloperator extra and a core that
exports `agentfem.learning.predict_fields`. Version strings alone do not
identify a development build. This is a local, CPU example; run from the
companion repository with a fresh output directory.

```bash
python examples/gino_geometry_operator/case.py --output outputs/plates
python examples/gino_geometry_operator/compare.py outputs/plates
python examples/gino_geometry_operator/replay.py outputs/plates/training/result.json
python examples/gino_geometry_operator/case.py --output outputs/repeat --seed 2027
python examples/gino_geometry_operator/case.py --output outputs/refined --refine
```

The case executes 18 training and four validation FEM solves, plus one
query-transfer solve. Validation widths are unseen. The query test changes
resolution at a known width. Do not count it as a fifth unseen geometry.
The 25% relative field L2 gate belongs to this demonstration, not to design.
The refinement experiment adds two FEM cases near a known failure at 0.82 m.
That probe is now a development diagnostic, not a blind test. Compare the
original validation and query checks again and retain the original result if
the candidate fails. The heat example extracts samples from a local in-memory
cache; it does not support resuming those samples from another process.

Use `load_operator(manifest, domain=..., fallback=..., expected_seal=...)`
from `agentfem_learning.neural_operators`. Keep the result directory intact.
The loader verifies the seal, accepted claims, model state and dataset
identity. It also checks component names and order, specification, geometry
configuration and dataset audit against the checkpoint. Pin
`expected_partitions={"training": train.fingerprint, "validation": val.fingerprint,
"test": None}` to require a particular split with no independent test used
at training time. The comparison script above requires current checkpoints
with these identities. Old results missing an explicit test check cannot
be deployed if they include test data, except where an equivalent GINO
transfer claim already covers the entire test set at worst-case tolerance.
The loader checks the numerical claim against the stored worst-case score
and training tolerance. Older FNO/TFNO results with only a pooled validation
claim need revalidation, not a renamed metric. Real-valued operators reject
complex channels rather than discarding phase. Model real and imaginary
parts explicitly as two labelled real channels when appropriate. Normalization
scales must be finite, positive and have the expected channel layout.
It checks the SHA-256 of the exact bytes passed to the weights-only
loader. The lower-level `load_predictor(path, expected_sha256=...)` can also
pin weights but does not check training acceptance. A self-consistent result
is not proof of authorship: pin a seal
from a trusted source. Supply a problem-specific domain and call
`operator.predict(fields, output_shapes=..., check=..., **inputs)`.
Check `metadata.data_quality.source_contract` on new runs. The writer checks
that the originally supplied dataset, effective training/validation data
and operator declaration have not changed before export. The loader checks
the source declaration and dataset identities when present, in addition
to checking the training record against the model state. A legacy artifact
without this block does not gain this guarantee by being loaded. For a
new study requiring it, retrain with explicit field metadata and units and
pin the resulting seal. Raw arrays passed to `predict` have no intrinsic
units: the caller must still use the documented convention.

The optional independent check in replay uses a manufactured exact solution.
Replace it for real problems; it is not a general error estimator.

Input channels must match each named field, even if moving one channel to
another field would leave the total unchanged. New checkpoints also retain
each parameter's per-case shape. Supply a leading case axis and finite values;
legacy checkpoints without shape metadata cannot check the original parameter
layout. A new point count or grid resolution is not itself a new channel and
requires separate transfer evidence.
Do not count an FEM fallback as a network success.
With the paired core, pass a separate `fallback_check(request, outputs)`
to `operator.predict` to require an independent pass before returning
solver fields. Unlike a rejected surrogate, a rejected FEM result raises.
See [the pipe example](../examples/structural_transfer/pipe_guard.py) for
separate sentinel thresholds and disjoint audit probes.

The comparison uses the same registered 6x6 point fields, not arbitrary new
meshes. It reports global and worst-case relative L2, worst absolute error
of the sampled peak and warm batch latency. Timing excludes model loading,
training and FEM data generation. Training budgets and preprocessing differ.
The simple baselines cannot directly answer new point sets. A single seed
does not establish a ranking for other problems.

For one bounded acquisition call `adapter.acquire(campaign, training, plan)`.
It runs the sampling plan, checks the new cases and scientific inputs, and
returns a merged dataset. Reserve validation and test cases separately.
Retraining and promotion are separate decisions; never overwrite the prior
accepted model just because training loss decreased.

For material histories, `compare_histories` accepts a mapping of candidate
factories fitted on training samples only. Provide specimen IDs in metadata
when multiple files refer to one coupon. The worst validation stress NRMSE
selects a candidate; only that candidate is scored on held-out specimens.
If none meet the validation threshold, both `selected` and `held_out` are null.
Stress acceptance does not certify the tangent, dissipation or structural solve.
Register any custom architecture before activating its extension.


## Compare a deployed operator on a new problem

With the paired development core, pass a **problem-owned** signature to a
sealed operator. This is a direct, live candidate for `learning.evaluate_fields`,
not permission to deploy it. Route and charge for high-fidelity calculations
only after independent review, never inside a candidate.

```python
operator = load_operator(
    manifest, expected_seal=trusted_seal, expected_partitions=partitions,
    domain=accepts_batch, device="cpu",
)
model = operator.bind(
    signature, boundary_encoding=boundary_description,
    domain_revision="plate-domain-v3",
)
checks = model.check(validation_inputs)
answers = model.submit(planned_inputs)  # optional, fixed requests only
```

The predicate receives the same structured batch as `operator.predict`;
a miss is an error during scoring, not an invitation to run a solver. Use
an immutable revision of the actual guard. The candidate identity includes
that revision, the training seal, the device and available runtime versions;
it cannot attest to arbitrary Python callbacks or changes in private memory.
Keep the reviewed environment and source with the study. An answer archive
contains physical inputs and outputs; inspect it before sharing.

By default, `batching="native"` keeps one forward pass per request. If you
need a fixed case axis, declare `batching="single"` **before** comparing
candidates. Each pass receives one complete geometry with all its probes.
The domain guard still sees the entire batch first. One bad row rejects
the batch. This can cost more, changes the model ID, and requires a fresh
review. Neither mode retries the other on failure. A custom tolerance on
`model.check` is a diagnostic, never the evaluation or submission protocol.

Declare these inputs, in order, excluding the leading case axis:

1. Trained field encodings including physical metadata, component order and shapes.
2. Each scalar model parameter as a `condition` with explicit unit and `shape=()`.
3. For GINO, the training coordinate names, nodes then queries (once if shared).
   Each is a Cartesian `coordinate`, named components x, y[, z], coordinate
   unit, `point_samples`, `registered_mesh_family`, metadata
   `{"coordinate_system": "cartesian"}`, shape (dimension, points).
   Duplicate points are not an encoding for the two sides of a crack.

The outputs keep the original encoding. A new GINO query size requires
distinct query coordinates and declared, passed `output_query_transfer`.
Revalidate the new layout. FNO and TFNO use the original grid. Field
binding requires the new source contract, no temporal encoding and no
operator fallback. Additional output bounds belong to the problem. A matching
boundary description is not a geometry or load test: enforce both in the
predicate. See the [heat review](../examples/gino_geometry_operator/README.md#independent-field-review).

Design references: [NeuralOperator's distinct geometry and query inputs](https://neuraloperator.github.io/dev/modules/generated/neuralop.models.GINO.html)
and [PyTorch's notes on batch-dependent roundoff](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).
The core still tests batch independence: a numerical issue is a failed check,
not permission to relax a tolerance after seeing the scores.


### Registered GINO outputs

Use `output_centering="registered"` only when the output points have a
known material registration and are **exactly the same set** in every
case. This experimental GINO option subtracts the training-only mean at
each location, then uses one residual scale per channel. It restores the
physical field before computing validation errors or answering predictions.
The default `"channel"` subtracts one global mean per channel as before.

Coordinate order may change. Coordinates must be finite and unique; a
different or partially observed query set fails. This is not nearest-neighbor
matching, a mesh transfer rule, or a way to merge crack faces. The stored
table adds one chart and one mean field to the trained artifact. Treat
both as potentially sensitive. Older readers expecting a channel mean
cannot load these states. Preserve the source layout, units and mapping
revision. No query-transfer claim is available on a fixed chart.

A deformation can be encoded as **input features** on a reference chart.
Then a new radius is not a new point-cloud identity to the provider.
Test physical parameter transfer independently with the same field contract
as a non-neural control; see [the plate example](../examples/structural_transfer/README.md#reference-chart-experiment).
