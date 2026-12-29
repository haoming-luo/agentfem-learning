# AgentFEM-Learning roadmap

AgentFEM-Learning is an optional companion, not the only route from AgentFEM
to machine learning. A user-owned model must remain executable through the
core `model.step(target=spec, executor=...)` boundary.

## Evidence gates

1. Packaging: run installed-wheel checks on the released core and main.
   Run the [workbench](workbench.md) on 0.6.2 and main. Keep the legacy
   0.5.2 path separate: a skipped capability is not evidence of support.
2. Operators: use the heat campaign as a regression, not a performance claim.
   The [structural comparison](../examples/structural_transfer/README.md)
   now freezes POD, MLP, registered FNO and eligible GINO comparisons before
   generating reference labels. Plate, bracket and pipe are **separate**
   families: unseen sizes, not unseen topologies. Include transfer across
   probe grids, local error and measured amortization in any promotion.
   For [initial guesses](../examples/checked_starts/transfer.md), charge
   nonmatching-mesh transfer and test new topology separately. An accurate
   seed does not establish a wall-time benefit. Keep model starts opt-in.
   [Model replacement](../examples/model_releases) now exercises reviewed
   local activation, withdrawal and rollback. A rehearsal by maintainers
   is not independent third-party adoption.
3. Materials: separate specimen groups before calibration. Compare native
   plasticity and learned candidates; require untouched experimental histories,
   consistent tangents, rollback/restart and structural reaction evidence.
4. Fracture: keep propagation disabled until traction-driven single and
   interacting cracks pass on every active tip across seeds and refinements.
5. Evaluate DeepONet, graph operators, transient reduced models, inverse
   problems, uncertainty and multi-fidelity acquisition only on problems
   with an independent reference and a competitive simple baseline.

## Release foundation

1. Keep the Williams Mode-III XDEM case as the provider, packaging, artifact,
   and analytical-evidence regression.
2. Test the wheel against released AgentFEM and current AgentFEM main on Python
   3.11 and 3.12 before publishing.
3. Keep framework dependencies in method extras. Installing the distribution
   alone must not install PyTorch, JAX, DeepXDE, or a neural-operator stack.
4. Record provider and framework versions, architecture configuration,
   scientific specification, state artifact, optimization history, and
   independent checks without pickling a live Python model into the result.
5. Preserve core `CrackSet2D` identity, paired one-sided trace samples, and an
   accepted training/validation/refinement `IntegrationEvidence` record.

## Next providers

### Neural fields

- **Milestone A -- single-crack vector elasticity (foundation implemented):**
  plane stress/strain, Mode-I/II mixtures, a physical jump, differentiable
  Williams enrichment, arbitrary straight-tip orientation, independent energy
  integration, and ring-resolved SIF/J now run through one AgentFEM Step. The
  common interaction integral is checked
  first against exact fields and an ordinary P2 FEM center crack. The
  finite-domain displacement/traction adapter now executes through a separate
  `experimental_solver` provider. The public Benvenuti et al. mixed-mode
  extended patch test now runs with a boundary-terminating crack, one explicit
  active tip, exact spatial Dirichlet enforcement, independently extracted
  `K_I/K_II`, and physics-quality checks. It is patch-test evidence, not a
  predictive finite-domain validation. The separate remote-traction
  Griffith study below checks the effect of increasing the domain, not
  asymmetric or mixed-mode interaction. A locally adaptive cut-cell rule gives every
  training, validation, and refinement point an explicit crack-side identity,
  preserves area, and records independent grid fingerprints.
- **Milestone B -- static multi-crack fields (experimental solver
  implemented):** mutually separated internal straight cracks now enter one
  joint energy solve. Crack and tip identities are stable, integration radii
  are limited by other cracks and domain boundaries, and every tip returns an
  independent ring-resolved SIF/J report. A manufactured disjoint-neighborhood
  test verifies the extractor. The remaining promotion gate is a public
  interacting two-crack benchmark in which every active tip satisfies the
  declared path-variation tolerance. Intersecting, touching, curved, and
  general boundary-terminating geometries continue to fail closed. The narrow
  supported form is one inactive crack mouth on a rectangular boundary plus
  one or more interior active tips declared through stable endpoint identity.
- **Milestone C -- research production (evidence foundation implemented):**
  the provider now emits one ParaView VTU containing the bulk grid and
  duplicated, coincident crack-face traces, so the two displacement values are
  not averaged into one. A memory-bounded multi-axis audit reduces each heavy
  run immediately to scalar metrics and per-tip evidence, and refuses
  acceptance when one required tip disappears. Network, integration density,
  random seed, and extraction-ring slices remain opt-in numerical campaigns;
  their results are not bundled as if they had already converged.
  Checkpoint/best-state and explicit warm start with cold-start fallback remain
  open.
- Add a DeepXDE binding only where `NeuralFieldSpec` can be lowered without
  pretending that arbitrary UFL is a valid strong-form residual.
- Keep each framework's backend selection inside its provider; the core
  contract must not assume PyTorch because DeepXDE also supports TensorFlow,
  JAX, and PaddlePaddle.

### Neural operators

- **Structured field foundation implemented:** core `ScientificFieldDataset`
  preserves complete channel-first fields, parameters, masks, case evidence,
  deterministic partitions and content identity without depending on a
  learning framework.
- **Official FNO/TFNO provider implemented:** the maintained `neuraloperator`
  models are selected through AgentFEM's ordinary Step provider. The companion
  owns normalization, deterministic splits, early stopping, best-state
  recovery, safe tensor-only model state, reloadable inference and bounded
  training evidence rather than cloning an FNO implementation.
- **First FEM-to-operator case implemented:** a family of AgentFEM steady heat
  solutions produces a fingerprinted source-to-temperature field dataset and
  held-out result evidence.
- **Scientific evaluator contract implemented:** named project-owned boundary,
  balance and applicability checks return ordinary `VerificationClaim`
  records. Their version and callable source identity travel with the result;
  missing required checks remain inconclusive rather than being inferred from
  supervised loss.
- **Resolution-transfer semantics implemented:** an independent test dataset
  satisfies this check only when its spatial resolution differs. Data leakage
  is rejected through disjoint train/validation/test case identities. The
  flagship heat workflow now generates independent fine-grid FEM cases and
  records their transfer error as a separate verification claim.
- **Experimental GINO provider implemented:** coordinate-defined registered
  mesh families use explicit input geometry, latent grid and output queries.
  Exact geometry groups form native batches; distinct geometries use
  gradient-accumulated micro-batches. Geometry transforms, radii, neighbor
  backend, state and held-out geometry evidence follow the ordinary
  `SimulationResult` lifecycle.
- **Continuous parameter-path evidence implemented:** a reusable scientific
  check now records per-output held-out field errors, the worst parameter
  location and isolated interpolation spikes along any declared scalar path.
  The provider-owned held-out claim uses the maximum per-case field error,
  with aggregate, median, 95th-percentile and per-output diagnostics retained
  as quantities, so easy geometries cannot conceal a failed held-out case.
  Every GINO result also carries a deterministic input/output point-permutation
  claim, rather than leaving point-order independence as a test-only property.
  Failed path evidence can now be reduced to a bounded, diverse refinement
  plan for new reference-solver samples. A strict refinement transaction now
  promotes trusted cases, removes them from validation, preserves a viable
  independent path, merges compatible field datasets, and records before/after
  fingerprints. Retraining remains an explicit ordinary Step action.
  This closes the first evidence-driven refinement loop exposed by the
  perforated-plate radius audit; it does not by itself promote GINO.
- **High-fidelity acquisition loop implemented:** failed independent path
  evidence can now propose new interval-midpoint cases rather than only
  promoting already computed validation fields. Plans are fingerprinted and
  lower directly to AgentFEM `SamplingPlan`, while acquired fields must match
  the plan before merging. Independent-seed field disagreement is available
  as an architecture-neutral candidate risk signal, explicitly not as a
  calibrated error bar. `NeuralOperatorCampaignAdapter` now binds the declared
  operator specification to AgentFEM's quality-gated field assembler, so
  initial Campaigns and later acquisitions share case identity, provenance,
  field shape and scientific-contract checks. Problem code owns only the
  scientifically meaningful extraction from one solver outcome.
- Complete GINO promotion beyond the registered heat and structural cases, independent
  output-query transfer, physics checks, cold installed-
  wheel reload and measured CPU/accelerator resource bounds. Add case-indexed
  ragged storage before claiming variable point counts; never pad irregular
  meshes merely to use an operator.
- Add external PDEBench/The Well adapters only as downloaded benchmark
  contracts; do not bundle their large datasets or make them the user API.
- Do not route neural operators through `NeuralFieldSpec`: a function-to-
  function map and a per-problem optimized field are different contracts.

### Learned constitutive models

- **Provider-neutral integration implemented:** AgentFEM owns small-strain
  material semantics, batched quadrature state, global Newton, increment
  rollback, portable restart, MPI and `SimulationResult`. This companion owns
  the optional PyTorch runtime and registered architectures.
- **DENIM v1 software acceptance implemented:** a fixed model revision,
  checkpoint checksum, dataset revision, 121-step material path and plastic
  three-dimensional symmetry bar form two fail-closed Goldens. The model is
  prepared explicitly and the solve remains offline.
- **Scientific evidence boundary implemented:** the published material-path
  and structural comparison receipt is authenticated separately with its
  source hash, scope and limitations. A software pass does not silently
  promote scientific maturity.
- **Cost-bounded clean-host acceptance implemented:** fixed public assets are
  re-downloaded, authenticated, converted and exercised from installed wheels
  in serial and two-rank MPI only when the dedicated workflow is explicitly
  dispatched. Ordinary documentation and unrelated provider changes do not
  trigger this heavier gate.
- **Non-proportional and structural convergence gates implemented:** the fixed
  model now passes a nested-resolution tension-torsion circle, exact rigid-
  rotation covariance, and a quadratic three-dimensional plastic cantilever
  with separate mesh and increment convergence axes. The path source defines
  topology only and is not misrepresented as a copper calibration.
- **Real-data pilot implemented, current asset rejected:** a generic uniaxial
  experiment contract now provides explicit column/unit mapping, source
  identity, bounded path reduction, axial-strain/free-traction mixed control,
  transactional failure and comparison metrics. On one immutable S355J2+M LP8
  coupon, the fixed synthetic DENIM v1 asset fails the 5% stress threshold and
  exits its declared domain. This closes the execution gap without claiming
  calibration.
- **Next gate:** select a licensed experimental campaign with at least three
  distinct specimens or protocols; freeze sample-level fit, validation and
  held-out partitions; train a new material-specific asset; then evaluate the
  untouched held-out samples. Do not mutate the fixed DENIM v1 identity or
  split one time history into misleading pseudo-independent samples. Only
  after accepted blind evidence should temperature, strain-rate, finite-
  strain, or additional learned architectures broaden the public claim.

## Promotion rule

A provider moves from `experimental_reference` only after it has a readable
case, deterministic small regression, independent scientific check, held-out
or external benchmark, dependency compatibility range, unsupported-case
declaration, and wheel-installed end-to-end test.

For the finite-domain provider, "runs" is deliberately not synonymous with
"validated". Boundary residual, independent integration, and optimization may
pass while one or more SIF rings remain uncertain. That result is useful
diagnostic evidence, not a benchmark pass.

## Current XDEM-D promotion ledger

| Gate | Current state | Promotion evidence |
|---|---|---|
| finite-domain mixed Mode I/II | public X-VEM extended patch test accepted | hard spatial boundary, one active tip, `K_I/K_II`, path, traction and equilibrium checks pass; classified as patch evidence |
| finite center-crack kinematics | public Westergaard extended patch test accepted | both active tips recover normalized `K_I` within 0.1%; equilibrium, face traction, energy refinement and independent SIF agreement pass |
| interacting two-crack field | symmetric elastic-sheet candidate compared at half-span 20 | four independently checked tips, including ordering; other geometries remain experimental |
| remote traction domain sensitivity | two separate three-size sweeps | Griffith and Denda reference discrepancies decreased at each tip at fixed spacing within each sweep |
| cut-domain integration | implemented and regression-tested | area-conserving regular/cut/tip cells, one-sided point identity, distinct training/validation/refinement fingerprints |
| multi-axis numerical stability | [five-axis symmetric sensitivity study](xdem_fracture_contract.md#separating-approximation-and-extraction-errors) | width, integration density, seed, tiling and ring checks passed for that configuration |
| discontinuous visualization | implemented and regression-tested | one VTU, duplicated crack-face nodes, explicit `CrackSide` and `CrackId` |
| independent SIF cross-check | implemented and regression-tested | interaction integral and zero-radius COD extrapolation must agree within the declared internal contract |
| crack growth | intentionally unopened | all previous gates must pass first |

The earlier traction-driven Griffith truncation is a negative scientific
result, not a completed gate. Exact rigid gauges, additive jump/Williams
channels, deterministic integration, and load-derived initialization removed
several numerical ambiguities, but the converged field still failed SIF,
path-independence, crack-face traction, and bulk-equilibrium acceptance. The
spatial hard-Dirichlet and active-tip milestone is now implemented. The
published X-VEM and exact Westergaard problems are intentionally classified as
extended patch tests because analytic fields supply admissible interior
liftings. The latter recovers both normalized center-crack `K_I` values as
0.99924; equilibrium, crack-face traction, energy refinement, path and
independent COD checks all pass. The original two-sheet traction-driven
model reached normalized `K_I` about 0.84 but failed the face traction gate.
The localized-sheet variant with a face residual penalty is a separate
candidate. The optional mirror projection is restricted to geometrically
symmetric midline cracks under paired normal loads. Its repeatability is
not evidence for unconstrained or off-axis predictions. Keep the negative
runs and inspect domain truncation separately before any growth work.

Registering a reference is not a solver pass. The single-crack reference uses
Benvenuti et al.'s public mixed-mode X-VEM problem and preserves its boundary
crack mouth as an inactive endpoint rather than inventing a second tip. The
two-crack values use Denda's Table 3, isotropic column [27], at `a/L=0.5`.
The inner tips (A) have factor 1.04796 and the outer tips (B) have 1.02795.
Legacy results with reversed targets require a fresh comparison under the
new reference identity. A finite-domain approximation must demonstrate domain-size
convergence before comparison to that limit.

For unequal lengths the reference is evaluated from closure moments, with
a cross-check against elliptic integrals and a left/right reflection test.
The [domain and reflection study](xdem_fracture_contract.md#unequal-cracks-a-four-tip-check-without-leftright-symmetry)
does not replace the five-axis study or establish off-axis transfer.

Official references:

- [Python package entry points](https://packaging.python.org/en/latest/specifications/entry-points/)
- [NeuralOperator user guide](https://neuraloperator.github.io/dev/user_guide/index.html)
- [DeepXDE backend installation](https://deepxde.readthedocs.io/en/stable/user/installation.html)
- [PyTorch serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html)
- [Benvenuti et al., mixed-mode X-VEM benchmarks](https://arxiv.org/abs/2111.04150)
- [Westergaard center-crack displacement formulation and verification](https://doi.org/10.1007/s10704-019-00351-3)
- [Denda (1999), Fig. 2 and Table 3](https://msvlab.ntou.edu.tw/journal/22-6/EJ061199900677.pdf#page=11)
- [Wang et al., XDEM graph-field architecture](https://www.nature.com/articles/s41467-026-76748-1)
- [Official XDEM reference implementation](https://github.com/yizheng-wang/XDEM)
