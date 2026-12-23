# XDEM fracture-field contract

AgentFEM-Learning treats the Extended Deep Energy Method (XDEM) as a neural-
field provider, not as a second fracture-data model. AgentFEM core owns the
scientific assets shared with FEM, XFEM, cohesive, and phase-field consumers.

## Public ownership

Core owns:

- `fracture.segment(...)` and `fracture.crack_set(...)`;
- stable `crack_id` and `tip_id` values, orientation, and content fingerprint;
- `FractureField2D`, the future one-sided field-access protocol;
- ring-resolved `StressIntensityReport` records;
- `IntegrationPlan`, `IntegrationEvidence`, and result trust.

The XDEM provider owns:

- discontinuous and Williams-enriched PyTorch representations;
- automatic differentiation, numerical integration execution, and optimizers;
- device/dtype policy, checkpoints, and compatible warm starts;
- conversion of its trained field into the core result contract.

A research project owns particular crack distances, materials, interaction
coefficients, plots, and conclusions.

## Geometry boundary

The first executable geometry family is mutually non-intersecting straight
cracks in a homogeneous two-dimensional linear-elastic domain. Curved,
intersecting, branching, boundary-terminating, growing, or three-dimensional
cracks are not silently approximated. They receive an addressable unsupported-
geometry error until another provider declares and verifies them.

Mode is not an input label. Loading, crack orientation, and material response
produce Mode I, Mode II, or mixed-mode results.

Traction-driven reference problems use point displacement gauges to remove the
three planar rigid-body modes. A gauge is not a concentrated load and does not
replace a physical support. This avoids clamping a complete remote boundary
merely to make the energy minimization unique.

## Integration and trust

Every energy solve distinguishes:

1. the integration rule seen by the optimizer;
2. an explicitly independent held-out rule;
3. one or more refinement rules;
4. boundary, jump, traction, and applicable physics-balance checks.

The executable provider uses deterministic, topology-aware cut-cell rules.
Ordinary cells use midpoint integration. Cells crossed by a straight crack are
clipped into two one-sided polygons and integrated by a positive second-order
triangle rule. A narrow neighboring band and grid-aligned crack cells use a
2-by-2 tensor rule; cells touching a crack tip use a 4-by-4 rule without
silently extending the crack through the cell.
Every point carries one side code per crack, and quadrature weights sum to the
physical domain area. Training, held-out validation, and refinement use
different deterministic grid variants and retain distinct fingerprints. If a
coarse cell intersects more than one crack, the provider fails and requests
integration refinement instead of guessing the topology. A crack-tip-
stratified Monte Carlo rule remains an implementation experiment: fixed random
clouds were observed to admit low training energy with a materially different
held-out energy.

The current default approximation is explicitly additive: a continuous mean field, one
two-sided jump network per crack, and one trainable Williams field per active
tip. A fully internal straight crack uses an LEFM-compatible elliptical jump
closure at its two active tips; a boundary crack retains a separate mouth/tip
contract. Square-root features are not also fed through the mean network. Complete
point gauges are imposed by an exact zero-strain rigid-motion projection rather
than a local penalty. Load-derived nominal SIFs may initialize the Williams
coefficients as a numerical preconditioner, but published target values never
enter training and acceptance still uses independently extracted SIFs.

The published `NN(x, rho)` crack-coordinate architecture and an
AgentFEM-Learning bounded-sheet variant are retained as internal, tested
representation candidates. In the Griffith diagnostic, the published
distance-decay coordinate produced a large crack-face stress layer, while
smoothing or removing that decay did not improve the independent SIF checks.
The centered-crack promotion candidate instead uses an analytic two-sheet
coordinate based on `sqrt(z^2-a^2)`. Its two traces differ only on the declared
finite crack and merge around both endpoints without a prescribed normal
transition layer. General problems retain the additive representation until
the two-sheet route passes the complete promotion gate.

Spatial essential data are serialized as a named field family rather than a
live callback. For a complete rectangular boundary, the trial field is
constructed as `u = u_lift + D u_free`, where `D` vanishes on every prescribed
edge. The default lift is transfinite interpolation of boundary traces. A
declared analytic interior lift is permitted only for an explicitly labelled
patch test; it is recorded in result metadata and is not counted as predictive
validation.

A boundary crack mouth and an active crack tip are different entities. Every
straight crack retains both stable endpoint IDs, while `active_ends` selects
only interior endpoints that receive Williams enrichment and SIF/J integration
domains. A boundary endpoint marked active fails before training.

Loss reduction is optimization evidence only. A large held-out gap, failure to
stabilize under refinement, or inconsistent physics balance keeps the result
uncertain even if training converged.

Every finite-domain result now carries two independent SIF estimates: the
domain interaction integral and a zero-radius extrapolation of two-sided crack
opening displacement. Once the leading square-root crack-tip singularity has
been removed by the COD formula, the remaining finite-radius correction is
analytic in `r`; the extractor therefore extrapolates the estimates linearly
against `r` and reports its own residual. Their disagreement is an explicit
verification claim; agreement does not prove correctness, but disagreement
prevents a single extractor from certifying an inconsistent field.

The exact Westergaard center-crack problem is a second public extended patch
test. It exercises two active tips and the finite branch cut and passes the
equilibrium, traction-free face, energy-refinement, path-independence, and
independent SIF-extractor gates. Because the analytic displacement is declared
throughout the domain, this evidence validates kinematics and diagnostics; it
does not replace the remote-traction predictive benchmark.

The published-reference gate additionally requires crack-face traction and
bulk-equilibrium residuals below their declared limits. An earlier
traction-driven Griffith diagnostic additionally resolves grid-aligned crack
faces and tips and uses the analytic two-sheet coordinate. Under the fixed
training budget it raised normalized `K_I` to about 0.84, reduced maximum path
variation to about 1.0%, and reduced extractor disagreement to about 28%.
Crack-face traction remained about 75%; bulk equilibrium was about 9.5%.
Consequently this is a substantial formulation improvement but still not a
promotion result. Channel-resolved evidence continues to identify the neural
field, rather than the Williams term, as the dominant source of remaining face
traction. The public hard-boundary Mode-I/II extended patch passes with
one active tip and is classified as patch evidence. In the original trial
space a crack-face penalty suppressed the physical crack response along
with the residual. It is not a default fix. The subsequent
[elastic-sheet study](#separating-approximation-and-extraction-errors)
uses a different trial space. Its symmetric Mode I results do not change
the earlier failure or establish mixed-mode traction performance.

## Discontinuous output

Sampling must retain both one-sided values and an explicit side label. A
visualization writer may duplicate crack-face nodes or use separate face
datasets; it must not average the two traces into one continuous nodal field.

The finite-domain provider writes a single
[unstructured VTU](https://docs.vtk.org/en/latest/vtk_file_formats/vtkxml_file_format.html).
Triangles replace cut quads, with separate surface node IDs on the two
faces and shared vertices beyond the slit. Coincident trace lines use
the original NPZ samples. Use **Warp by Vector → Displacement**; never
merge coincident points. `CrackSide` is relative to the oriented segment
normal; `CrackId` is one-based in segment order. Select `TraceSample == 1`
for just the trace rows. `SampleXY` records where values were actually
evaluated, including near (not at) singular tips. The scientific NPZ
retains planar stresses. VTU adds σzz = ν(σxx + σyy) in isotropic plane
strain and zero in plane stress. Never estimate a peak or K from display
nodes. A display cell intersected by multiple cuts requires refinement.

To inspect trusted earlier results with the new topology, preserve the
original experiment and choose a **new** output file. Obtain the expected
seal independently. Only the export needs to reload the bound weights.

```python
from agentfem_learning.neural_fields import xdem

checks = xdem.review_finite_domain(path, expected_seal=pin)
view = xdem.export_finite_domain_view(path, "views/split.vtu", expected_seal=pin)
```

Review uses the same recorded-ring reductions, integration, reference and
physics checks as the installation gate. Export alone can visualize failed
cases too; it does not grant trust. See the
[four-tip exercise](../examples/finite_domain_benchmarks/FOUR_TIPS.md) for
a separate equilibrium calculation, new rings and an actual VTK reader.
The finite-domain Step also registers `stress_intensity.csv` in the
manifest. Each active tip gets one row in physical units with the geometry
fingerprint. Its `tip_status` describes extraction, not solver acceptance.
For the coordinate frame, sign convention and radii use the companion
`stress_intensity.json`; normalized reference factors are kept separately
in `published_benchmark.json`.

## Convergence gate

For a two-crack problem, convergence is not one loss curve. The promotion
record retains four stable tip identities and audits network architecture,
training and independent integration density, random seed, and SIF/J
integration-ring resolution. Ordered axes compare their two finest declared
levels; unordered seeds and tilings compare every pair. Each comparison
applies the same per-tip contract to `K_I`, `K_II`, and `J`, and
separately limits path variation. Missing or renamed tips make the report
uncertain. Heavy network objects and sample arrays are released after every
case so evidence storage remains bounded.

When a problem factory embeds a published reference, the provider writes a
`published_benchmark.json` artifact and attaches the comparison to
`SimulationResult`. A failed reference remains a first-class failed claim; it
is never converted into an accepted result merely because training completed.
Where reference tips have distinct values, their ordering must also be
preserved separately in each mode. For example, predicting 1.04 everywhere
would be within 5% at every Denda tip yet miss the interaction entirely.
The minimum predicted gap divided by the reference gap quantifies this
contrast. Tied reference tips have no imposed ordering.

## Promotion sequence

1. analytical and FEM verification of an interaction/domain integral
   (implemented);
2. one Mode-I vector-elastic manufactured XDEM benchmark (implemented on the
   slit annulus) and one public mixed-mode finite-domain extended patch test
   (implemented and accepted, but not predictive validation);
3. one inclined mixed-mode geometry benchmark (implemented for arbitrary tip
   translation and orientation on the manufactured slit annulus; external
   finite-domain geometry remains a promotion gate);
4. multiple separated straight cracks with stable per-tip reports
   (equal and unequal collinear opening comparisons below; non-collinear
   interaction and unconstrained mixed-mode validation remain open);
5. bounded-memory multi-axis convergence and discontinuous ParaView output
   (implemented; five-axis numerical evidence is limited to the symmetric
   two-crack configuration described below);
6. Campaign provenance, checkpoint/best state, and explicit warm start with a
   cold-start fallback.

Crack growth, XDEM-C phase fields, fatigue, inverse identification, and neural-
operator generalization remain later capabilities and do not block this static
foundation.

## Localized finite-segment coordinates (experimental)

For a straight internal segment use local coordinates normalized by the
half-length, z = x + i y. The optional representation
`localized_sheet_gradient` supplies the real and imaginary parts of
R − z and y(z/R − 1), with R = sqrt(z−1) sqrt(z+1). The first term
removes the affine far field and the second represents angular variation
without a non-decaying background. These geometry features do not consume
published stress intensities. They are singular at the tips: do not sample
their derivatives there. The ordinary network and independent trainable
Williams amplitudes still determine displacement.

For traction-free faces, `crack_face_penalty` adds a dimensionless squared
traction penalty to the optimization only (default zero). Training face
midpoints use twice the point count per face of the verification rule, so
none coincide. The verification rule, physical energy and acceptance limits
are unchanged. Check both field quality and tip values:

```bash
python examples/finite_domain_benchmarks/case.py --case center --localized-sheet --crack-face-penalty .01 --output outputs/localized
python examples/finite_domain_benchmarks/case.py --case two --localized-sheet --crack-face-penalty .01 --output outputs/localized
```

Use separate output roots for each seed, sample count and half-span.
The benchmark CLI retains the result and exits nonzero if either the
published comparison or the overall verification is rejected. With an
attached reference, the integration gap limit is 3%, not the general 5%.
Both training and validation strain energies are compared with the refined
rule. For traction loading with only homogeneous prescribed displacements,
`validation_external_work` denotes the **final** load functional L(u), not
the work accumulated along a ramp. Linear elasticity requires L(u) = 2U.
The check normalizes the absolute discrepancy by the greater of |L(u)|
and twice the refined strain energy. A zero response to a nonzero load
fails this check. Nonzero displacement data require reaction work, so the
traction-only identity is omitted in that case.
Convergence requires the active tip set: a boundary mouth is not a missing
tip. Repeated identities or non-finite mode components invalidate the run.
One passing finite truncation cannot establish infinite-domain convergence,
nor does a successful single-crack test establish multi-crack prediction.

For a square expanding-domain study, keep the target cell spacing fixed:
for example, run the same center-crack model at half-spans 8, 12 and 16
with 4,096, 9,216 and 16,384 target points respectively. Then run:

```bash
python examples/finite_domain_benchmarks/domain_audit.py outputs/span{8,12,16}/center/result.json --output domain.json
```

The audit checks corner gauges in normalized coordinates, but keeps
crack coordinates, traction, material, seed and network fixed in physical
units. It reports actual spacings, replays all fields and compares the
two largest domains. This is a sensitivity check, not a proof of the limit.
For the symmetric elastic-sheet center crack (seed 2026, face penalty
0.01), the worst normalized Mode I errors at these sizes were 2.23%,
0.96% and 0.42%. Both tips approached the Griffith value of one.
With two collinear cracks, half-spans 10, 15 and 20 at the same three
target counts kept the grid spacing at 0.3125. The worst normalized
errors decreased from 3.10% to 1.73% to 1.03%, with improvement at all
four tips. These are separate domain studies, not a common-spacing
comparison of single- and double-crack solutions.

### Unequal cracks: a four-tip check without left/right symmetry

For two separated collinear slits with centers at ±L and half-lengths
a and b, `collinear_pair_reference(a, b, L)` computes the infinite-plane
opening factors. The common divisor is σ√(π min(a,b)), **not** the isolated
factor of each crack. We specialize the closure conditions and endpoint
limits in [Journal of Mechanics (2021), Eqs. 25, 27, 29](https://doi.org/10.1093/jom/ufab023)
to unit opening. This is a calculated reference, not experimental data.
Two Gauss–Chebyshev rules (128 and 256 nodes) must agree. Tests check
the independent elliptic-integral formula and the equal-length table.
Reference factors are for scoring, not inputs to the displacement field.

From the repository root, train both orientations independently:

```bash
for side in left right; do
  python examples/finite_domain_benchmarks/case.py --case two --elastic-sheet \
    --mirror-y --crack-face-penalty .01 --domain-samples 16384 --seed 2026 \
    --"$side"-half-length .75 --output "outputs/$side"
done
python examples/finite_domain_benchmarks/reflection_audit.py \
  outputs/left/two/result.json outputs/right/two/result.json --output reflection.json
```

At L=2, a=1 and b=0.75, increasing the half-span from 10 to 15 to 20
(4096, 9216, 16384 target points respectively) reduced the worst reference
error from 2.75% to 1.39% to 1.01%. Each tip improved. At half-span 20,
exchanging the two lengths and mapping start to opposite end changed
normalized opening by at most 0.00075 and J by 0.144% relative to the larger
value, including shifted rings. Both source and replay must pass and the
additional mirror check limits each difference and normalized shear to 0.02.
Reflection across the **crack line** is imposed: zero shear here is not
evidence for mixed-mode accuracy. No crack advance is enabled.

### Measure interaction, not just individual tips

Run the same training command with `--right-half-length 0.75`, varying
`--half-center-spacing L` and `--sheet-order p` independently. Keep every
combination, even if its Step ends with a failed verification. For example,
if the four output directories are named by the two controls:

```bash
python examples/finite_domain_benchmarks/interaction_audit.py \
  outputs/L{1.2,1.5}-p{2,4}/two/result.json --output interaction.json
```

The audit compares each inner tip to the outer tip on **the same crack**,
then compares that signed difference with the analytical difference.
It uses both the original and shifted rings, checks the full grid of cases
and rejects other changes such as a different seed. A small denominator
can make contrast much harder to resolve than the individual factors.
The diagnostic is not a new pass threshold or a rule for crack growth.

| L | p | Worst tip error | Crack-face traction error | Worst contrast error |
|---:|---:|---:|---:|---:|
| 1.20 | 2 | 0.85% | 1.83% | 3.80% |
| 1.20 | 4 | 0.79% | 0.36% | 1.73% |
| 1.50 | 2 | 0.99% | 0.73% | 6.99% |
| 1.50 | 4 | 1.00% | 0.59% | 7.41% |

These runs used a square half-span of 20, 16384 target points, seed 2026,
crack-line symmetry and a 0.01 face penalty. More modes reduced the face
residual in both pairs but did not always improve the interaction measure.
The default order remains two.

For current finite-domain manifests the installed acceptance gate also
reconstructs the tip averages, J and variation from the stored ring data,
checks the validation grid, recomputes energy differences and rechecks the
published comparison, when present. A historical report without the full
metrics does not pass this gate. Replaying its weights for a separate
diagnostic does not change its original record.

Both domain and convergence audits accept `--tips-csv tips.csv`.
Rows use the same physical units as the sealed tip reports, not the
dimensionless published factors. The baseline occurs on multiple axes;
count unique source seals for the number of trained fields.

Recheck a trusted local result without retraining or rewriting its seal:

```bash
python examples/finite_domain_benchmarks/ring_audit.py outputs/localized/two/result.json --output shifted.json
```

The audit replays the weights on CPU, uses four shifted rings with 36 × 144
quadrature, and reports each tip and the maximum normalized change. A rejected
source cannot pass this check. This tests extraction sensitivity on the same
field, not an independent field solution. For exchanged results, pin a trusted
seal via `load_finite_domain_field(path, expected_seal=...)`. Older checkpoints
containing executable objects are not supported; do not disable weights-only
loading.

### Separating approximation and extraction errors

Use one shared base run and change **one factor per run**. For instance with
the two-crack case above and 8,192 domain points, repeat with hidden layers
`32 32 32` and `64 64 64`, domain counts 12,288 and 16,384, and seed 2027.
Use `--hidden-layers`, `--domain-samples`, and `--seed` respectively. Then run:

```bash
python examples/finite_domain_benchmarks/convergence_audit.py base/two/result.json \
  --network narrow/two/result.json wide/two/result.json \
  --integration dense/two/result.json denser/two/result.json \
  --seed repeat/two/result.json --output axes.json
```

Use a fixed depth for width comparisons. Ordered refinement axes compare the
final two levels in sorted order. Seeds have no refinement order: all pairs
must pass and the report retains each comparison. Two seeds test repeatability,
not a distribution. Never omit a failed seed from the declared ensemble.

The finite-domain runner and Step share a single field acceptance policy.
An axis can have stable tip outputs while the overall report is uncertain:
every field, including coarse levels, must also pass. Generic tip-only
studies without an assessment callback report `field_status: not_evaluated`;
their status describes stability alone.

Optimizer seeds do not vary the energy integration grid. For a separate
tiling sensitivity check, keep the optimizer and target count fixed. Repeat
the base run with `--quadrature-variant 1` and `--quadrature-variant 2`
(base: 0), then pass both result paths to the audit's `--quadrature` option.
The Python equivalents are `finite_domain_spec(..., quadrature_variant=1)`
and `run_finite_domain_convergence(..., quadrature_variants=(0, 1, 2))`.
These are three deterministic permutations of cut-cell grid offsets, not
statistically independent samples. Compare all pairs. Duplicate grids are
not replication evidence; use a larger sample budget if grid rounding
collapses the variants.
The audit also checks all sources and replays shifted rings. A passing
published comparison at each level need not imply convergence: a mode near
zero can change sign. Inspect each component and J. The additional SIF-vector
change is diagnostic only and never overrides a failing component.

For purely normal paired tractions on a rectangle with cracks along its
horizontal midline, `--mirror-y` optionally projects displacement onto the
reflection-symmetric subspace **before** imposing the rigid gauge. This is a
different trial space, not a correction to reported intensities. Re-run all
levels with the same option. Keep the unconstrained result as a control;
do not infer general mixed-mode accuracy from symmetry-constrained fields.

For internal straight cuts, `--elastic-sheet` instead adds analytic vector
enrichments to a smooth neural displacement. Let z be the local complex
coordinate scaled by segment half length. The decaying potential
`F = -1 / (sqrt(z-1) sqrt(z+1) + z)` and its square each provide a pair
of plane elasticity solutions through their real and imaginary parts and
normal-distance-weighted derivatives. The two default powers allow different
strengths at the segment ends. Set `--sheet-order p` (1–8, default 2) to
span F through F^p. Each power contributes two coefficients per segment,
initially zero, trained jointly with the MLP without reference SIF data.
The order is part of the problem metadata and saved network shape;
older elastic-sheet fields without this setting still use two powers.
These replace the cut-off Williams terms. The basis satisfies bulk
equilibrium away from the cut, but the smooth correction, free faces
and outer tractions still require independent checks.

For example, train a symmetric two-segment candidate and replay it:

```bash
python examples/finite_domain_benchmarks/case.py --case two --elastic-sheet --mirror-y --crack-face-penalty .01 --domain-samples 16384 --seed 2026 --output outputs/elastic
python examples/finite_domain_benchmarks/ring_audit.py outputs/elastic/two/result.json --output elastic-rings.json
```

A rigid gauge alone cannot establish the applied load. On each outer
edge the audit evaluates stress times the outward normal at twice the
training edge density, using staggered midpoints. It compares unconstrained
components with the applied traction (zero on free faces), excluding
displacement reactions. The worst edge vector RMS divided by the problem
stress scale must be at most 5%. For fully prescribed displacements there
are no such components; inspect the displacement check instead.
The replay also checks the original full-area quadrature and a different
set of SIF rings. It recomputes missing equilibrium or traction evidence
for historical fields without modifying their manifests.

**Symmetric two-crack sensitivity study.** With the above settings and the
Denda reference (Table 3, column [27], a/L = 0.5), vary only one control
per training run. Use three hidden layers throughout. Reintegrate each
field on the shifted rings described above. The ten fields gave:

| Axis | Levels | Largest gated change |
|---|---|---:|
| Width | 32, 48, 64 | 0.34% |
| Target point count | 8,192, 12,288, 16,384 | 0.45% |
| Seed | 2026–2029 | 0.64% |
| Tiling | 0, 1, 2 | 0.47% |
| Base-field rings | original, shifted | 0.08% |

Across all ten, the worst normalized Mode I error on shifted rings
was 1.22%. The largest full-area equilibrium RMS was 2.35%; the
largest prefix RMS was 3.93%. Crack-face and outer-edge traction errors
were at most 1.28% and 0.71%. Inner and outer tip levels stayed ordered
on both sets of rings. These are development runs at fixed half-span 20
with a symmetry constraint, not independent experimental validation,
a mixed-mode test, or a statement of domain-size convergence.

**Historical sensitivity study, not a solver acceptance.** An earlier
bulk check only used the first 256 points of row-ordered quadrature,
which could miss every tip. Replaying the symmetric 16,384-target field
gave 3.09% on that prefix but 53.15% over the area. This invalidates
the earlier overall promotion, not the individual SIF comparisons.
The revised gate requires both RMS values to remain within 10%. It
integrates squared stress divergence with physical area weights over
the full validation rule in bounded batches, without removing tip
cells. Per-cell-kind fractions and the worst location accompany
the result. Reassess earlier fields with `equilibrium_audit.py
RUN/two/result.json --output audit.json`; ring audits also recompute
missing full-grid evidence without modifying saved runs.

For the symmetric two-crack example (`--localized-sheet --mirror-y
--crack-face-penalty .01`, 1,000 Adam epochs and 12 L-BFGS steps), the
8,192-target tiling audit failed: the largest J change was 10.06% against
8%, despite acceptable individual reference comparisons. Repeating at
16,384 targets gave 2.04% over the three tiling pairs. With this denser
base, other maximum changes were 1.10% (width 48 to 64, depth three),
2.93% (12,288 to 16,384 targets), 2.40% (all six pairs of seeds 2026–29)
and 0.11% (base vs shifted rings). Across ten fields the worst shifted-ring
Mode I reference error was 2.91%, and worst path variation 5.13%.
These are one-factor slices, not a factorial design or an independent
holdout. The infinite-plane reference is approximated on a finite rectangle.
This check concerns four stationary tips; it does not validate growth.

For a hard three-degree-of-freedom rigid gauge, the interaction integral
uses stress and gradient evaluated before rigid translation and rotation.
The reported displacement and its gradient retain the prescribed gauge.
This separates the zero-strain motion from quadrature error in the auxiliary
field. Signed angular midpoints are paired across the extension line, and
the core sums signed contributions with compensated summation. No component
is clipped, including for symmetric cases.
