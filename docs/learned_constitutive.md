# Learned constitutive provider

For data-only comparisons see [history selection](../examples/history_selection.py).
For a loaded rate-independent law and multiple independent strain-controlled
paths on **one exact coordinate grid**, use
`learned_constitutive.run_small_strain_material_histories(material, paths)`.
It returns one `LearnedMaterialHistory` per path in order. At each knot the
material receives a batch; paths need no padding or artificial time steps.
An invalid state, out-of-domain response or requested cutback rejects the
batch. Inspect warnings. Use the singular `run_small_strain_material_history`
for mixed control and nonmatching timelines. Neither path trains the law.

`agentfem-learning[constitutive]` is the maintained PyTorch runtime for
AgentFEM's framework-neutral learned-material contract. It is optional and does
not affect XDEM or neural-operator installations.

The public loading path is architecture-neutral:

```text
LearnedConstitutiveSpec
  -> verified local model bundle
  -> architecture registry
  -> cached batch material
  -> AgentFEM quadrature transaction
```

One explicit activation makes the provider available to the ordinary
AgentFEM material and Step workflow:

```python
from agentfem import extensions, materials

extensions.load_extension("agentfem-learning.learned-constitutive")
material = materials.learned(spec)
```

`spec` is an AgentFEM `LearnedConstitutiveSpec`; it remains independent of
PyTorch and may be serialized before this optional package is installed.

Every bundle contains:

```text
model.json
weights.safetensors
SHA256SUMS
README.md
```

The manifest uses `agentfem.learned_constitutive.bundle` version `1.0.0`.
Unknown schemas, versions, weights, or checksums fail before inference.

`model.json` declares kinematics, stress/tangent conventions, named
parameters, versioned state layout, required inputs, capabilities, dtype
policy, applicability domain, dataset identity, and the weights digest. The
provider never infers an architecture from a filename and never downloads
during a solve.

The Torch provider checks a local package requirement such as
`agentfem-learning>=0.1.0a1` in `provider_compatibility`. This is a
compatibility check, not an installation request. No URLs, extras or
environment markers are evaluated. Only analytic or autodiff consistent
tangents qualify for the implicit capability. The extension can be
registered before importing Torch; model execution requires the extra.

## DENIM v1

DENIM is the first registered architecture, not a special AgentFEM workflow.
Its discrete update keeps small-strain J2 kinematics explicit and uses compact
neural functions for hardening and recovery. The memory-channel count comes
from the manifest; the state size is `13 + 6 * channels`.

The five positive integer architecture settings are `channels`, `hidden`,
`isotropic_neurons`, `direction_iterations` and `bisection_iterations`.
The stress update and its derivative use the same iteration counts.
The decoder checks the actual weight bytes again before loading and copies
directly into the requested precision, without a float32 intermediate for
float64 weights. CPU float64 is the reference runtime. MPS requires
explicit float32 and a compatible specification; no downcast is implicit.

The published fixed identities used for acceptance are:

- model: `HaomingLuo/AgentFEM-DENIM` at
  `5629df0a23a3d1ed43e9de2150e3d33cb979fdc1`;
- dataset: `HaomingLuo/AgentFEM-Material-Loading-Memory` at
  `c84f416e5a71daa157e406c50afc3fc73509b9ca`.

Prepare those files explicitly, then authenticate and migrate the trusted
legacy state dict:

```bash
hf download HaomingLuo/AgentFEM-DENIM denim-expanded.pt \
  --revision 5629df0a23a3d1ed43e9de2150e3d33cb979fdc1 \
  --local-dir prepared
python examples/learned_constitutive_denim/prepare_bundle.py \
  prepared/denim-expanded.pt models/denim-expanded
```

The preparation command rejects any checkpoint whose SHA-256 differs from the
published fixed asset. The equivalent low-level Python API is:

```python
from agentfem_learning.learned_constitutive.denim import convert_legacy_checkpoint

convert_legacy_checkpoint(
    "prepared/denim-expanded.pt",
    "models/denim-expanded",
    channels=2,
    model_revision="5629df0a23a3d1ed43e9de2150e3d33cb979fdc1",
    dataset_id="HaomingLuo/AgentFEM-Material-Loading-Memory",
    dataset_revision="c84f416e5a71daa157e406c50afc3fc73509b9ca",
    expected_checkpoint_sha256="db9b7ee5425f50ef6fdbefb04757bd13797769da7ca022a0b4ad83033b304888",
)
```

The migration uses `torch.load(..., weights_only=True)` and writes only a
`safetensors` state dict. The formal runtime will not deserialize the legacy
checkpoint.

## Runtime and trust boundary

- default device: CPU;
- default precision: float64;
- one loaded model per bundle/device/dtype in a Step lifecycle;
- direct rank-local batch inference;
- fixed-old-state automatic-differentiation tangent;
- separate elastic, isotropic-hardening, kinematic-hardening, plastic-work,
  and modeled-dissipation channels plus yield, incompressibility, PEEQ,
  finite-state, and applicability diagnostics;
- no network access and no silent high-fidelity fallback.

For a worked three-dimensional reversal, independent scalar J2 control,
and offline review before a guarded solve, see the
[cyclic patch](../examples/learned_constitutive_denim/cyclic_patch/README.md).
The return map now refines the bracket with a secant and differentiates the
consistency residual at the root. Differentiating the discrete sequence of
Boolean bisection decisions is not an algorithmic tangent. A changed return
map requires fresh checkpoint and admission evidence. No weights are changed.
The first derivative check applies away from the yield switch; this is not
a higher-order differentiation API.

The fixed 121-step reference path gives approximately `292.547 MPa` maximum
absolute stress and `0.00952709` final PEEQ. The fixed three-dimensional
symmetry-bar regression reaches plastic flow under `0.004` prescribed axial
displacement through AgentFEM's ordinary global Newton, quadrature-state and
result lifecycle. Both records are evaluated by the acceptance contract that
ships in the wheel.

The next two gates now add information that a fixed Golden cannot provide. A
non-proportional isochoric tension-torsion circle is evaluated at nested
increment resolutions and after a rigid rotation. Its public Abaqus source is
used only for the path topology because that page describes a different
material calibration. A three-dimensional plastic cantilever then checks
reaction convergence across quadratic mesh refinement and load-increment
refinement. Five unique cases cover the two axes through one shared reference
case. Peak PEEQ near the clamp is retained as a diagnostic, not used as the
mesh acceptance quantity. The verifier checks the ordered mesh and increment
levels, completed increments and agreement of the shared case. It recomputes
the last-two changes from the individual responses. At the material point,
the stress maximum and final PEEQ must also follow from the saved histories;
matching summary numbers alone cannot pass. Old partial reports without the
underlying evidence need to be regenerated.

Published comparison evidence is authenticated separately. It records
material-path and structural-reaction errors together with the exact scope of
the reference comparison. This separation is deliberate:

```text
fixed software Golden       -> is this exact integration still reproducible?
published scientific receipt -> what comparison evidence currently exists?
declared limitations         -> what has not been established?
```

Passing the first two questions does not declare every finite-element result
or every material represented by DENIM to be validated. See the
[material-memory laboratory](material_memory_and_denim_lab.md) for a
beginner-readable explanation.

## Calibration evidence

`learned_constitutive.calibration` defines the promotion contract for a real
material: stable source and reuse terms, raw-data SHA-256, immutable model
identity, explicit units, disjoint fitting/validation/held-out sample IDs, and
accepted blind metrics. The example template deliberately has
`status: not_established`; changing the label cannot make it pass while data,
partitions or metrics remain placeholders. This is the remaining scientific
gate for DENIM v1, not a missing solver feature.

Use trimmed identifiers and explicit units (`1` for dimensionless values).
Report nonnegative errors against nonnegative upper limits, not signed
biases; counts must be positive integers. The validator rejects placeholder
text and common floating revisions such as `main`. It cannot authenticate a
custom revision or detect the same specimen relabelled with a different ID.

The first real-data pilot now exercises that boundary. A generic experimental
history contract reads explicitly mapped columns and units, fingerprints the
source file, preserves sample identity, reduces a curve without smoothing it,
and translates a uniaxial coupon to axial-strain/free-traction mixed control.
The local Newton solve uses trial state atomically: failed iterations and
out-of-domain steps are never committed.

Against Hartloper et al.'s published S355J2+M LP8 coupon, the mixed-control
residual is below one pascal, but fixed DENIM v1 stops out of domain and gives
about 24.46% stress-range-normalized RMSE on the accepted prefix. This is a
useful rejected baseline, not a calibration. The compact receipt is
`evidence/denim_v1/experimental_pilot.json`; raw experimental arrays remain at
their licensed source.

### Selection on separate specimens

Download the summary CSV and cleaned ZIP from the Hartloper archive linked
below. Keep their original filenames; the example checks both archive digests.

```bash
python examples/learned_constitutive_denim/coupon_comparison.py DATA report.json --bundle BUNDLE
```

The example uses HEM320 flange true strain, time in seconds and true stress
converted from MPa to Pa. It subtracts the first strain and stress and takes
a contiguous prefix with absolute strain ≤ 0.02 and accumulated strain travel
≤ 0.028. The fit uses LP3 S1 and LP4 S1. Validation uses LP3 S2 and LP5 S1.
Only a validation winner within the 5% worst stress-range NRMSE gate reaches
LP3 S3 and LP6 S1. These are separate specimens, not all unseen loading
protocols. The two fitted candidates use linear hardening; the optional
learned model is frozen. An out-of-domain refusal cannot be scored on a
shorter prefix or trigger reselection after testing. A rejected comparison
writes the evidence and exits nonzero. This does not calibrate DENIM.

Both examples pass only fitting and validation histories to
`compare_histories(..., load_held_out=loader)`. After selection, the loader
receives a tuple of reserved IDs exactly once. The returned IDs, raw source
digests and specimen identities are checked before scoring. If no candidate
qualifies, `held_out_loaded` is false and `sources` excludes those IDs.
The ZIP digest still covers the entire compressed archive; the held-out
CSV members are not decompressed or parsed in this case. Callers supplying
all histories eagerly retain the original behavior.

For a two-stage comparison, give `compare_histories` the same
`candidate_ids`, split and gates in both calls. Pass `validation_only=True`
first, with planned test IDs but no loader. Save the report. On confirmation
use `expected_selection=saved["selection_id"]` with `load_held_out`.
The ID covers development histories (including metadata, which must be
JSON-compatible), ordered partitions, candidate IDs, gates and validation
scores. The holdout has its own `held_out_id`. A recipe ID is not proof
of fitted parameters: the cyclic example checks the entire fit record
before it reads an independent specimen. See the
[minimal runnable comparison](../examples/history_selection.py).

The comparison also fingerprints the ordered coordinate, strain and
stress values after preprocessing. Changing a file name or re-encoding
a CSV does not make the same numerical sample an independent test.
Use `limits={"maximum_absolute_stress_error_pa": ..., "absolute_work_error_j_per_m3": ...}`
for additional per-specimen gates on both validation and test. The
ranking remains worst-specimen stress NRMSE. Inspect `passed` for the
joint result: `stress_gate_passed` describes the test NRMSE only. Signed
work is a path integral, not dissipation. For near-zero net work prefer
an absolute bound to `signed_work_relative_error`.

Each fit records active bounds, cost and the singular values of the residual
Jacobian after normalizing each nonzero column. A deficient rank (condition
number reported as null) means the fitted coefficients are not separately
identified to first order. A full local rank is neither proof of a unique
global solution nor a confidence interval. In particular, monotone tension
alone cannot separate linear isotropic and kinematic hardening.

### Separate cyclic protocol transfer

The LP3 source filenames explicitly flag oscillation and correction. Do
not silently remove those records or replace a failed LP3 result. Run a
second, distinct experiment with different protocols:

```bash
python examples/learned_constitutive_denim/cyclic_transfer.py DATA cyclic.json
python examples/learned_constitutive_denim/cyclic_transfer.py DATA web.json --section web
python examples/learned_constitutive_denim/cyclic_transfer.py DATA plate.json --section plate
```

Fit LP4 and LP2, validate on LP1 and LP7, and reserve LP9 and LP10 for the
winner only. LP4 is reused as training, never as a test. The experimental
controls are unchanged except for a longer travel budget of 0.08 to
exercise reversals. This classical comparison does not extend the domain
of the frozen neural model. Compare linear combined hardening with one
Armstrong–Frederick branch using backward Euler and the nonnegative root of
the consistency equation. The axial backstress update is
`(backstress + C * delta_plastic_strain)/(1 + gamma * abs(delta_plastic_strain))`.
Here C is the uniaxial modulus, not a tensor coefficient. Both models
face the same 5% worst-specimen gate; neither is a 3D material validation.

The second command independently refits on HEM320 web specimens with the
same loading protocol split. It does not transfer fitted flange parameters
to the web. In the original archive the worst validation errors (linear /
recovery) were 7.79% / 8.08% on the flange and 11.69% / 12.36% on the web.
Neither study qualified for held-out testing.

The plate command uses only the S355 J2+N `WP3_PLT15_CRM12` series: the
archive reuses IDs elsewhere. Both LP1 and LP7 repeats are in validation,
including source filenames flagged for oscillation or buckling; those
flags do not establish when the problems occurred. Worst errors were
10.69% / 6.96%. The recovery law met 5% on both LP7 specimens but missed
on both LP1 specimens, so LP9 and LP10 remained sealed.

### Archive-wide stress screening

```bash
python examples/learned_constitutive_denim/cohort_audit.py DATA cohort-study
python examples/learned_constitutive_denim/frozen_protocols.py DATA cohort-study
python examples/learned_constitutive_denim/frozen_protocols.py DATA cohort-study --include-lp3
python examples/learned_constitutive_denim/cohort_audit.py DATA work-study --work-limit 0.05
```

The first command groups the pinned index by source and parent folder.
Plan from its `lp` column and its unique
`hidden_index` rather than assuming specimen names are unique. Every
series with all six protocols is planned, including repeats. The two
rate-independent models use ordered sample indices because some files
lack time. These coordinates are **not seconds**. Fit LP4/LP2 separately
per series and apply the same 5% worst-specimen stress NRMSE to LP1/LP7
and then, only for validation winners, LP9/LP10. Do not pool materials.

Explicit protocol prefixes in a specimen ID or filename can veto an
inconsistent index label but never replace it. Quarantine the whole
affected cohort, including all repeats. The ZIP directory screen
quarantines both sides of matching size/CRC
pairs before unpacking. This is a conservative flag, not proof of equality.
In this revision the two LP2 files at index rows 139 and 288 have identical
SHA-256 despite distinct section labels. Neither group enters the results
as a passing material. The first command exits nonzero on any refusal or
failure; inspect `summary.json`, `protocol_conflicts.json` and
`quarantine.json`. The second command
evaluates every accepted fit unchanged on LP5, LP6 and LP8 and records
the original fit digest. Neither command validates a 3D law, energy
balance, rate dependence or neural weights.

In the pinned revision, 25 groups have nominal coverage. Three are
quarantined for inconsistent labels and two for duplicate content.
In particular row 45 is listed as LP1 but both its ID and file say
LP3. It was already used in validation; it cannot serve as a new test.
Of 20 evaluated series only the 12.5 °C/s HAZ group passed the original
stress gates. Its frozen recovery model missed LP5 (13.27% NRMSE)
even though LP3 passed (3.10%). The additional work-limit run is a
retrospective sensitivity study: LP7 work error was 5.14%, so no
candidate progressed to testing in that run. These are numerical
results for two uniaxial models, not evidence of a transferable fit.
Recreate the cohort reports before reusing an old study: a missing or
changed fit digest, mismatched partition or conflicting identity stops
the extension rather than silently taking an old fit.

### Does another recovery scale improve transfer?

```bash
python examples/learned_constitutive_denim/spectrum_validation.py DATA cohort-study spectra
python examples/learned_constitutive_denim/spectrum_replay.py DATA cohort-study spectra
```

Use the complete conflict-screened study with its extra protocol replay
(`--include-lp3`). The first command uses the same development histories
only, with four fixed recovery spectra (inverse strain): [0], [200],
[50, 500] and [25, 200, 1600]. Sum parallel axial backstresses; solve
the monotone scalar consistency equation by bracketing the plastic
increment. The zero-rate limit is linear combined hardening. Fit the
moduli separately for each series. Require both worst stress-range
NRMSE and worst relative signed work error ≤5%. Report local sensitivity
and bounds: a fitted modulus at a bound is not an identified mechanism.

The second command never selects a model. It replays only the winner on
the exact test and supplementary histories **already opened** by the
previous study. It refuses new cohorts and checks ordered specimen
fingerprints. For a discretization check it inserts 4, 16 or 64 substeps
per measured strain increment and compares stress only at original
measurements. The one-step fit is unchanged. This cannot reveal
unmeasured reversals, and the recorded signed work need not be dissipation.
This retrospective comparison is not new blind evidence or a neural fit.

## References

- [AgentFEM-DENIM fixed model revision](https://huggingface.co/HaomingLuo/AgentFEM-DENIM/tree/5629df0a23a3d1ed43e9de2150e3d33cb979fdc1)
- [AgentFEM material-loading-memory fixed dataset revision](https://huggingface.co/datasets/HaomingLuo/AgentFEM-Material-Loading-Memory/tree/c84f416e5a71daa157e406c50afc3fc73509b9ca)
- [Abaqus simple proportional and non-proportional cyclic tests](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-cyclictests.htm)
- [PyTorch function transforms and Jacobians](https://docs.pytorch.org/docs/stable/func.api.html)
- [Safetensors format](https://huggingface.co/docs/safetensors/)
- [Hartloper et al. cyclic and tensile coupon database](https://doi.org/10.5281/zenodo.6965147)
- [Immutable pilot sample in the authors' processing repository](https://github.com/ahartloper/rlmtp/blob/6ad0092094d0de3d00cb573bbb8ff22d2fb338a7/Examples/HEM320C-LP8_Specimen_1_processed_data.csv)
