# Neural operators in AgentFEM-Learning

## Capability boundary

A neural operator approximates a mapping between functions. AgentFEM keeps
that task separate from a neural-field solver, which optimizes one physical
field problem, and from a parameter-to-quantity surrogate.

```text
FEM cases -> ScientificFieldDataset -> NeuralOperatorSpec
          -> maintained provider -> SimulationResult + reloadable model
```

AgentFEM core owns field meaning, units, geometry policy, case identity,
partitions, provenance and result evidence. AgentFEM-Learning owns maintained
framework bindings and training execution. NeuralOperator owns the
FNO/TFNO/GINO architectures and numerical layers. A laboratory-owned model may consume the
same core contracts without using this companion.

## What does a label mean?

Two fields named `vm` in Pa at the same probes need not be the same
observable. At a neutral axis the stress tensor changes sign but its von
Mises invariant does not. Taking the invariant before a projection can
produce a finite value even when the exact stress is zero. Run the
[manufactured bending control](../examples/structural_transfer/recovery_order.py)
with a serial FEM installation. Declare the chosen operation **in order**:

```python
vm = learning.FieldEncoding(
    "vm", "output", "Pa", representation="point_samples",
    mesh_policy="registered_mesh_family", shape=(1, 101),
    metadata={"kinematics": "plane_stress",
              "processing": ["L2_P1", "sample", "von_mises"]},
)
```

Use the same encoding in the specification and each dataset. FNO, TFNO
and GINO compare field metadata as JSON, including processing order.
Tuple vs list is not a change. Put timings, mesh counts and case notes in
dataset or case metadata, not channel metadata. GINO can change the number
of output locations across partitions without changing the observable.
This check compares declarations, not the correctness of the extractor.

Set `coordinate_system`, `coordinate_unit` and, for direct datasets,
`parameter_units` (a name-to-unit mapping) in dataset metadata.
Campaign supplies parameter units from its parameter space. A conflict or
an inconsistent declaration across partitions stops training. Units
unknown throughout stay unknown, not dimensionless (`"1"`); no automatic
unit conversion is performed. For a registered acquisition, use the same
declarations before buying more labels. A successful training record
includes `metadata.data_quality.source_contract`: original dataset and
specification fingerprints, parameter units and coordinate convention.
The original dataset may include an automatic validation split; use
`partition_fingerprints` for the actual training, validation and test sets.

## Current provider

`agentfem-learning.neuraloperator` supports FNO and TFNO on fixed, structured
observation grids. Every field uses the explicit layout
`(case, channel, spatial...)`. Scalar case parameters may be declared in
`NeuralOperatorSpec.parameter_inputs`; the provider broadcasts them as
constant channels while preserving their named dataset record.

The provider performs:

- deterministic train/validation partitioning;
- per-channel normalization fitted only on training cases;
- reproducible shuffled mini-batches;
- AdamW optimization, early stopping and best-state restoration;
- held-out relative L2 error in physical units;
- optional independent resolution-transfer testing;
- disjoint case-identity enforcement across training, validation, and test data;
- safe tensor-only state persistence and reloadable prediction;
- a bounded `TrainingLedger` and ordinary AgentFEM `SimulationResult`.

Training stays inside the public AgentFEM workflow:

```python
extensions.load_extension("agentfem-learning.neuraloperator")

result = model.step(
    target=operator_spec,
    dataset=field_dataset,
    n_modes=(8, 8),
    hidden_channels=32,
    output="outputs/heat_operator",
).solve_result()
```

The saved tensor state is a deployable artifact rather than a reference to the
training process:

```python
from agentfem_learning.neural_operators.neuraloperator import load_predictor

predictor = load_predictor("outputs/heat_operator/operator_state.pt")
fields = predictor.predict(
    {"heat_source": new_source_fields},
    parameters={
        "source_amplitude": amplitudes,
        "source_center_x": centers,
    },
)
```

Input names, parameter names, output names, channel statistics, architecture,
and the training-dataset fingerprint travel with that state. A missing named
input or parameter therefore fails before inference instead of being matched
by array position alone.

The model artifact is loaded with PyTorch's restricted `weights_only` path.
Provider configuration and scientific metadata are primitive records rather
than a pickled live Python model.

## Geometry-informed operator

The experimental GINO route learns one operator across a registered family of
coordinate-defined finite-element fields. Its public data layout is
`(case, channel, point)` plus coordinate arrays `(case, point, dimension)`:

```python
operator_spec = learning.NeuralOperatorSpec(
    architecture="gino",
    inputs=(load_encoding,),
    outputs=(response_encoding,),
    boundary_encoding="explicit point coordinates",
    required_checks=(
        "held_out_field_error",
        "geometry_transfer",
        "output_query_transfer",
    ),
)

result = model.step(
    target=operator_spec,
    dataset=training_dataset,
    validation_dataset=validation_dataset,
    test_dataset=unseen_geometry_dataset,
    input_geometry="nodes",
    coordinate_system="cartesian",
    coordinate_unit="m",
    latent_shape=(16, 16),
    n_modes=(8, 8),
    input_radius=0.25,
    output_radius=0.25,
).solve_result()
```

`input_geometry`, the regular `latent_shape`, and optional `output_queries`
have different meanings and remain separate. Physical coordinates are mapped
to one training-fitted unit box; the transform, units, neighborhood radii and
backend are stored with the model. The default `native` neighbor backend is a
reviewed PyTorch fallback and does not require Open3D or `torch-scatter`.

NeuralOperator currently requires every native batch to share geometry. The
provider therefore groups exact geometry fingerprints, uses ordinary batches
inside a group, and accumulates gradients across distinct-geometry
micro-batches. Every case still carries its own geometry identity and no case
is padded.

Stored case count and independent operator-input count are reported
separately. The latter fingerprints input fields, declared parameters, input
geometry, and output queries together for GINO. For FNO/TFNO the network
receives index-grid arrays and parameters, not coordinate annotations.
Changing annotations alone cannot create an independent input. At fixed
resolution, supplied grids must agree between partitions. A new resolution
does not prove a new physical domain. All providers check component order,
channel counts and parameter shapes across partitions.
Automatic validation splitting keeps
all exact replicas in one partition; explicit partitions with pairwise input
leakage and duplicate inputs with contradictory outputs fail before training.
This makes replicated files visible without letting them inflate validation
evidence.

### What the network actually receives

Physical identity and model-input identity are separate checks. Distinct
samples can become identical after fitting normalization on training data
and converting to the model's precision. The second audit compares the
actual normalized fields, expanded parameters and (for GINO) unordered
node/feature pairs and query clouds. Training fails on a new collision,
including within a single partition. Check
`metadata.data_quality.model_inputs` for the dtype and unique counts.
GINO also rejects distinct locations that round to one point and uses
model precision for geometry-transfer claims. A new load alone does not
make an unresolved shape change a new geometry.

This provider currently accepts `dtype="float32"` only. With NeuralOperator
2.0.0, spectral layers use complex64 buffers; setting a double default
does not make the complete operator double precision. A float64 request
is rejected rather than silently downcast. Rescale the physical inputs,
review the split, or choose another provider when necessary. This restriction
does not change the FEM solve, XDEM or constitutive provider precision.

Every maintained NeuralOperator result carries an
`operator_dataset_integrity` verification claim. It records the independent
input count and confirms that contradictory deterministic labels and exact
training-input replicas in evidence partitions were rejected before
optimization.

The supplied dataset and the actual fit partition need not be identical.
For FNO, TFNO and GINO, `metadata.data_quality.partition_fingerprints`
identifies the actual training, validation and optional test datasets
(`null` if absent). The same split and training options enter the scientific
inputs. Custom checks receive only the fit subset as `training_dataset`
even on an automatic split. Use the validation dataset to select models;
do not submit a final test dataset during candidate training.

`held_out_fields.npz` contains validation fields used for checkpoint
selection. An explicit `test_dataset` adds a separate
`independent_test_error` claim on the worst case and output field, even
if the resolution and geometry are unchanged. A failed independent test
blocks acceptance irrespective of the validation score.

```python
from agentfem_learning.neural_operators.neuraloperator import load_predictor

predictor = load_predictor("outputs/gino/operator_state.pt")
fields = predictor.predict(
    {"load": load_on_new_geometry},
    input_geometry=new_nodes,
    output_queries=query_points,
)
```

The first provider deliberately requires `registered_mesh_family` field
semantics and rejects padded or masked point clouds. It supports different
coordinates across cases, but does not claim unseen topology generalization,
ragged per-case point counts, or physical validity from training loss alone.
`geometry_transfer` is emitted only for exact geometries absent from training;
its stated domain is registered topology deformation. A changed independent
output query set is reported separately as `output_query_transfer` only when
the corresponding input geometry occurred in training. Thus a finer query grid
is neither mislabeled as a new physical geometry nor confounded with one.
On reload, each transfer claim must match its recorded worst-case error.
Claims based on the independent test set must also match its score, even
when a separate `independent_test_error` check passed.

## Evidence is not inferred from loss

The generic provider can compute held-out field error. Boundary error,
conservation or balance error, and out-of-distribution behavior depend on the
physics and must be supplied by a reviewed problem adapter. A named
`OperatorCheck` receives the held-out physical prediction, reference fields,
dataset, specification, and metrics, and must return an AgentFEM
`VerificationClaim`. Its version, callable identity, and source hash are part
of the result's scientific inputs. When required checks are unavailable, the
result records an inconclusive claim and does not silently promote the model.

```python
check = OperatorCheck(
    name="conservation_or_balance_error",
    evaluator=heat_balance_check,
    version="steady-heat-v1",
)

result = model.step(
    target=operator_spec,
    dataset=field_dataset,
    check_evaluators=(check,),
).solve_result()
```

The built-in `resolution_transfer` claim is emitted only when an independent
test dataset actually changes the spatial resolution. Supplying another
dataset on the training resolution remains ordinary held-out testing and does
not satisfy that check.

Geometry operators also need evidence between the chosen training nodes.  A
small mean validation error can hide one severe interpolation failure inside
the parameter domain.  The reusable parameter-path check consumes an
independent, ordered validation slice and records both the worst physical-field
error and isolated interior error spikes:

```python
from agentfem_learning.neural_operators.neuraloperator import (
    parameter_path_reliability_check,
)

path_check = parameter_path_reliability_check(
    "hole_radius",
    output_tolerances={"displacement": 0.08, "von_mises_stress": 0.15},
    maximum_spike_ratio=2.5,
)

result = model.step(
    target=operator_spec,
    dataset=training_dataset,
    validation_dataset=independent_radius_path,
    check_evaluators=(path_check,),
).solve_result()
```

The path must contain at least three distinct parameter values and independent
reference fields.  The resulting claim identifies the worst case and spike
location; it does not infer continuity from optimizer loss or from distance to
the nearest training point.

The FNO, TFNO and GINO providers share `held_out_field_error`. Its
acceptance value is the maximum relative L2 across cases and output fields.
Each field has its own denominator: metres and pascals never share a norm.
Validation informs checkpoint selection; it is not an independent test.
A nonzero prediction
against an exactly zero reference has no relative score and raises an error.
The global score is the largest field-wise global error, while case
percentiles use the worst field in each case. The global,
median-case, 95th-percentile, and per-output errors remain available as result
quantities, so many easy geometries cannot hide one failed held-out geometry.

For geometry paths that are sensitive to the hard output-neighborhood cutoff,
the provider exposes the compact-support kernels maintained by NeuralOperator:

```python
model.step(
    target=operator_spec,
    dataset=training_dataset,
    output_weighting_function="half_cos",
    output_weighting_scale=1.0,
)
```

This changes only the output GNO quadrature weighting. It must be selected by
held-out and path evidence; AgentFEM-Learning does not silently change the
architecture after seeing validation results.

When a path fails, the same evidence can produce a bounded simulator-sampling
plan:

```python
from agentfem_learning.neural_operators.neuraloperator import (
    parameter_path_refinement_plan,
)
from agentfem_learning.neural_operators import apply_parameter_path_refinement

plan = parameter_path_refinement_plan(
    path_claim,
    existing_values=training_dataset.parameters["hole_radius"],
    maximum_candidates=3,
)

refinement = apply_parameter_path_refinement(
    training_dataset,
    independent_path_dataset,
    plan,
)

result = model.step(
    target=operator_spec,
    dataset=refinement.training_dataset,
    validation_dataset=refinement.validation_dataset,
    check_evaluators=(path_check,),
).solve_result()
```

The plan balances measured field risk with distance from existing samples. It
does not synthesize labels. `apply_parameter_path_refinement(...)` promotes
only cases that already carry trusted reference fields, removes them from the
validation path before merging, preserves at least three independent path
points, and records before/after dataset fingerprints. Values not yet computed
must first be evaluated with AgentFEM or another declared reference solver;
their dataset can enter through `merge_operator_datasets(...)`. Retraining
remains the ordinary `model.step(...)` workflow rather than a second hidden
trainer.

For genuinely new cases, keep acquisition separate from promotion:

```python
from agentfem import campaigns, datasets
from agentfem_learning.neural_operators import (
    NeuralOperatorCampaignAdapter,
    merge_parameter_path_acquisition,
)
from agentfem_learning.neural_operators.neuraloperator import (
    parameter_path_acquisition_plan,
)

acquisition = parameter_path_acquisition_plan(
    path_claim,
    existing_values=training_dataset.parameters["hole_radius"],
    maximum_candidates=2,
)
space = campaigns.ParameterSpace.create(
    campaigns.RealParameter("hole_radius", 0.10, 0.25, unit="m")
)
sampling = acquisition.sampling_plan(space)

report = campaign.run(sampling, output_directory="outputs/acquisition")

adapter = NeuralOperatorCampaignAdapter(
    specification=operator_spec,
    coordinate_names=("nodes", "queries"),
    extract=lambda case, outcome: datasets.FieldCaseData(
        fields=read_fields(outcome.artifacts),
        coordinates=read_coordinates(outcome.artifacts),
    ),
)
acquired_dataset = adapter.assemble(report, quality="engineering")

merged = merge_parameter_path_acquisition(
    training_dataset,
    acquired_dataset,
    acquisition,
)
```

The acquisition plan inserts high-risk interval midpoints rather than
relabelling predictions as truth. It lowers to AgentFEM's existing explicit
`SamplingPlan`, so case identity, resume, execution evidence and failure
handling remain owned by Campaign. The returned field dataset must match every
requested parameter value before it can be merged. The problem adapter still
declares how one solver artifact becomes physical fields; it no longer owns
case iteration, quality gating, array stacking, provenance transfer, or the
operator-schema check. Initial training campaigns and later acquisitions use
the same adapter and therefore the same scientific contract.

For a bounded follow-up use
`adapter.acquire(campaign, training_dataset, acquisition, reserved_values=holdout_widths)`.
It preserves the training quality gate and refuses duplicates or any proposed
width reserved for evaluation before solving. A complete campaign input
manifest is required; cores exposing `campaign.input_manifest()` also catch
changed scientific inputs before execution. The result is checked again
before merge. Declare the reserved axis explicitly: distinct case IDs alone
cannot detect two load amplitudes on the same geometry.

Independent-seed predictions can also be reduced to a provider-neutral risk
signal with `operator_ensemble_disagreement(...)`. It reports normalized
per-case field disagreement and can rank an unlabelled candidate pool through
`parameter_candidate_acquisition_plan(...)`. This is deliberately an
epistemic-disagreement proxy, not a calibrated uncertainty interval: small
ensemble spread does not prove that a field is physically accurate.

FNO/TFNO remains the structured-grid route rather than a universal finite
operator. GINO is the coordinate-aware route under the
[geometry-informed provider contract](gino_provider_contract.md). Both remain
experimental until their independent promotion evidence is complete.

### More than one design variable

Keep the Campaign plan **unlabelled**, including previously observed cases.
Use case IDs, not array offsets. At each round:

```python
from agentfem_learning.neural_operators import campaign_acquisition_plan

pool = campaign.plan(candidate_sampling)
decision = campaign_acquisition_plan(
    pool, training=training, pending_ids=in_flight,
    reserved_ids=holdout, reserved_axes=("radius", "spacing"),
    budget=12, maximum_candidates=4,
)
receipt = decision.summary()  # review first; this does not spend anything
if authorized and decision.case_ids:
    result = adapter.acquire(campaign, training, decision, output_directory=round_dir)
    training = result.training_dataset
```

The optional axes exclude a whole **exact** group even at another load.
Keep near-duplicates, correlated families and test labels separate upstream.
Without scores this chooses distant eligible cases per unit cost. Optionally
pass nonnegative `scores` (e.g. ensemble disagreement) with a versioned
`score_source`, and positive integer `costs`; each mapping must cover **only
and all** eligible IDs. We use the core's normalized numeric and one-hot
categorical encoding, Euclidean distance to the nearest observed, pending
or already chosen case, multiplied by 1 + score/max(score), divided by
cost. Without anchors use distance 1; all-zero scores add no weight.
Ties use ascending case ID. Distances at or below `minimum_spacing` are
ineligible. This greedy rule is neither an optimum nor a calibrated risk.

Budget is an integer allowance **after** commitments. Receipt `spent` is
the selected charge, not actual run time or permission to launch. Reserve
credits and coordinate competing writers outside the selector. Keep the pool,
training set, score and cost tables. Recompute with the same inputs and
call `decision.verify(saved_receipt)`; the fingerprint is not a signature.
Planning alone accepts `observed_ids` instead of training; adapter execution
requires a bound dataset and a core exposing `Campaign.input_manifest()`.
For an end-to-end comparison see [budgeted fields](../examples/budgeted_fields/README.md).

### When a cheap solve is available

Distinguish a correction learned **offline** from inference that still
needs one forward solve per new request. For the former, use
`paired_field_differences(coarse, fine, assumption=...)` and learn a map
to the residuals. For the latter, one small NumPy reference is:

```python
from agentfem_learning.neural_operators import CoarseFieldCorrector

model = CoarseFieldCorrector.fit(
    coarse_training, fine_anchors, feature="vm", scale=1e6,
    rank=8, length_scale=0.5, regularization=1e-7,
    assumption="Same geometry, traction and registered probes; only mesh h varies.",
)
prediction = model(new_coarse_solutions)  # one row per coarse case
```

Each input is a ScientificFieldDataset. The anchors must be an exact
parameter subset of training, with matching coordinates and input arrays.
Use the same coarse source at inference. The model learns a centred POD
basis from the coarse feature, then regresses **fine minus coarse** against
the projected features for the paired rows. Coordinates in this feature
space are divided by the square root of field size and by `scale` (in the
field's unit). The response adds the predicted residual to each supplied
coarse field. Neither a fine label nor a fine solve belongs in the query.

`agentfem_learning.reduced.KernelFieldRegressor` is the shared multi-output
Gaussian ridge baseline. It expects distinct training feature vectors and
aligned finite real fields, and rejects ill-conditioned fits. Use for small
designs: dense fitting scales cubically in training count. No clipping or
automatic eligibility decision. Shape agreement alone cannot prove physical
compatibility, e.g. matching boundary conditions, stress recovery or probes
on new geometry. Verify those in the project and keep independent checks.
Keep input costs and query-time FEM work in the reported comparison; a
corrected coarse solution is not a direct surrogate answer. See the
[equal-budget tutorial](../examples/budgeted_fields/FIDELITY.md).

## Storage progression

The first field-dataset backend uses compressed NPZ plus a JSON manifest. It is
portable, lossless and appropriate for tests and laboratory-sized datasets.
Large transient or three-dimensional campaigns will add optional chunked Zarr
storage behind the same `ScientificFieldDataset` contract. Storage choice must
not alter field semantics or trainer code.

## References

- NeuralOperator documentation and maintained model library:
  <https://neuraloperator.github.io/dev/user_guide/index.html>
- Fourier Neural Operator:
  <https://doi.org/10.48550/arXiv.2010.08895>
- Geometry-Informed Neural Operator:
  <https://doi.org/10.48550/arXiv.2309.00583>
- Deep ensembles for predictive uncertainty:
  <https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html>
- Multi-resolution active learning of Fourier neural operators:
  <https://proceedings.mlr.press/v238/li24k.html>
- Survey of multifidelity methods, Peherstorfer, Willcox & Gunzburger:
  <https://arxiv.org/abs/1806.10761>
- Greedy sampling for regression (input diversity):
  <https://arxiv.org/abs/1808.04245>
- Pool-based sequential active learning for regression:
  <https://arxiv.org/abs/1805.04735>
- Active learning with selective PDE time-step acquisition:
  <https://proceedings.mlr.press/v267/kim25m.html>
- Zarr chunked array specification: <https://zarr.dev/>
- PDEBench: <https://github.com/pdebench/PDEBench>
- The Well: <https://github.com/PolymathicAI/the_well>
