# Geometry-disjoint structural regression

Requires the development core exposing `learning.select_field_model`.
For an initial smoke test with no meshing or training, run
`python quickstart.py`. It compares nearest and linear field interpolation
for a tapered axial bar against the exact displacement profile. The tip
check uses numerical quadrature; an out-of-range query goes to the exact
formula, not an extrapolated surrogate. The following campaigns instead
generate 2D finite-element references.

Run from this directory, in a serial FEniCSx environment with Gmsh and SciPy:

```bash
python case.py runs/structures
python case.py runs/fine --h .035
python compare.py runs --output runs/comparison.json
python case.py runs/refined_mesh --family bracket --h .0175
python compare.py runs --family bracket --train-dir fine --reference-dir refined_mesh --output runs/bracket.json
```

Each family is a separate plane-stress, isotropic, small-strain problem.
Size means hole radius on a left-clamped tensile plate, leg thickness on
a top-clamped L under downward end traction, or wall thickness for a
quarter annulus with symmetric cuts and internal pressure. SI units.
Quadratic displacement on linear triangles. The 192 moving probes per
geometry sample displacement and P1 recovered von Mises stress. Values do
not resolve the singular peak of an ideal sharp bracket corner.

Fit six-mode POD on eleven sizes after removing the known linear load
factor. Select linear or shape-preserving cubic interpolation on five
other sizes, then score only the winner on five untouched sizes. Both
loads stay together. Worst-case relative L2 limits of 5% displacement
and 10% stress are example policies, not engineering standards. Mesh
discrepancy enters the reported errors. This compares interpolation
within a family, not generalization between topologies.

## Independent stress-only ranking

After generating all three mesh directories, train one geometry operator
per family. Do not pass a previously evaluated mesh as a new blind split.

```bash
python operator_case.py runs runs/operator2026
python case.py runs/blind --blind --h .0175
python rank.py runs runs/ranking.json
```

The final comparison uses five new sizes and a new 1.5 MPa load per family,
not the five sizes inspected in the displacement/stress exercise. All 192
probe locations are fixed by geometry. Two six-mode POD interpolators, an
MLP and a 1D FNO over the ordered probes exploit known load linearity. The
GINO candidate instead learns load dependence from the two training loads,
using physical coordinates; its training result must be accepted before
it may compete. The two approaches have different priors. Only the winner
by worst validation stress error is evaluated against the blind FEM cases.
Warm batch timings exclude training, model loading and initial data creation.
An absent training duration is unknown, not zero. Rerunning different
seeds on this same blind split does not produce independent test evidence.

### Freeze the decision before generating the tests

Use the paired core with `candidate_ids` and `expected_selection`. Run
after training the operators. No `blind` directory is needed here:

```bash
python frozen_ranking.py runs runs/operator2026 freeze
python frozen_ranking.py runs runs/operator2026 solve
python frozen_ranking.py runs runs/operator2026 confirm
```

The first command selects within each family, fixes the recipe, source
digests, candidate IDs, validation fields and metrics, pressure/traction and
12 planned sizes. A GINO without an accepted seal and matching partition
fingerprints cannot compete. The second generates 36 new reference cases.
The last command repeats the validation decision and checks its exact ID
before loading that family's labels. Only the winner predicts the new
cases. A test failure remains a failure, never a reason to try the runner-up.
Use deterministic CPU settings and identical packages across phases.
The saved baseline identities describe deterministic fitting recipes, not
exported network weights. Archive the frozen plan separately if the output
directory is shared. Fixed sizes are a replay, not fresh blind evidence,
after the first run.

In the development run the plate and bracket selected MLP; the pipe
selected POD-PCHIP. The largest per-case relative L² errors over the new
sizes were 4.86%, 3.45% and 0.29%, respectively. The bracket still had a
13.79% maximum absolute pointwise difference normalized by the case peak.
Run `python bracket_hotspot.py runs` to replay that MLP and repeat all 12
bracket sizes with 8.75 and 5 mm reference meshes. The diagnostic keeps the
original decision intact. It checks the final two FEM levels at a 1% L²
tolerance, not the pointwise accuracy of the MLP.

### Correct the bracket near its re-entrant corner

After the hotspot audit, run:

```bash
python bracket_correction.py runs runs/bracketCorrected
```

The 12 audited sizes are now **development** data. Add six 5 mm FEM
anchors at existing training widths. Interpolate either the fine stresses
alone or the fine-minus-coarse predictor residual at unit traction. Only
use this scaling under positive proportional loading in linear elasticity.
Rank by the largest point difference divided by each case's local reference
peak within 100 mm of the corner. Require worst-case L² below 10% overall
and 5% locally, normalized maximum differences below 8% at both scales,
and an overall reference mesh change below 1% in L².

The corrected MLP won validation (6.06% maximum local difference versus
11.76% uncorrected and 6.50% for interpolation of fine stresses alone).
On 12 new sizes, only that model was tested. Worst local L² was 4.58%
and normalized maximum difference was 5.92%. Just 4–10 probes per case
fall inside the region. This is not an estimate of stress at the singularity
or evidence that the MLP always beats the cheaper interpolator.

`python economics.py runs/ranking.json runs/cost.json` estimates how many
additional validation-sized batches recover training FEM, winner fit and
one fine validation batch. It compares saved mesh/solve/probe timings with
warm inference on already prepared inputs. It excludes candidate search,
independent testing, input preparation for new queries, I/O, loading and
fallback. This optimistic scenario is not a measured end-to-end speedup.

## Unseen pressures and independent output queries

Use a paired core exposing `learning.scale_linear_response`. Run the diagnostic
first. Freeze the comparison before opening the separate confirmation set.

```bash
python pipe_transfer.py runs runs/operator2026/pipe/result.json runs/diagnostic.json
python pipe_transfer.py runs runs/operator2026/pipe/result.json runs/confirmation.json --confirm
```

Each set contains five new thickness/pressure pairs. The model receives
192 input probes, predicts at 481 locations and is checked again with
permuted queries. For a plane-stress annulus of outer radius 1 m and inner
radius a, Lamé stresses are p a²/(1−a²) times (1−1/r²) and (1+1/r²) in
the radial and circumferential directions, with radii in metres. All errors
are per-case, equal-sample relative L² against this analytic field.

Compare direct inference with inference at 1 MPa followed by proportional
scaling. The latter is a separate predictor using known linear physics, not
the model's learned load interpolation. The POD baseline also exploits this
prior and interpolates its output on the known material grid. The command
reports both variants but exits nonzero if **direct** inference exceeds 10%
or the independent FEM control exceeds 1%. A successful scaled diagnostic
never conceals a failed direct predictor.
Costs cannot rescue a rejected model or change the selected winner.

## Two geometry parameters, two physical outputs

Run from this directory with both packages and SciPy >= 1.13 installed.
Choose a fresh output directory. Do not regenerate partitions between
training and ranking: the model binds to the exact dataset manifest.

```bash
python plate_campaign.py study training
python plate_campaign.py study validation
python plate_train.py study --seed 2026
python plate_train.py study --seed 2027
python plate_campaign.py study test
python plate_compare.py study
```

Training reads only the training and validation datasets. The comparison
requires an intact manifest and matching fit/validation fingerprints with
no provider test set for a neural candidate to qualify. Older artifacts
without partition fingerprints are diagnostic only. The test dataset is
opened only for a frozen winner; its geometry order must match the design.

Vary the common hole radius and centre spacing under fixed 1 MPa traction.
49 P2 training cases form a tensor grid. Validation and test each use 18
different off-grid geometries with half the mesh size. Compare two GINO
seeds with linear and cubic interpolation on the same registered 192 probes.
The interpolators assume stable material probe order; they are not models
for arbitrary query sets or topology changes.

Require worst-case relative L² at most 10% for recovered von Mises stress
and 5% for the displacement vector, scored separately on the validation set.
Reject failed provider checks before ranking. Minimize worst validation
stress error among eligible models; only the winner sees the test request.
Inspect `study/comparison.json` for thresholds, split IDs, field errors,
provider rejections and the final decision. These are sample errors against
a refined numerical solution, not guaranteed peak errors or a mesh certificate.

## Can a small nested fine mesh campaign correct coarse fields?

Reuse only the training and validation datasets from the two-parameter
study above. Generate 16 fine anchors on every other grid line, then 18
fresh confirmation geometries on previously unused checkerboard cells:

```bash
python plate_campaign.py study paired
python plate_campaign.py study confirmation
python plate_correction.py study
```

`paired_field_differences(coarse, fine, assumption=...)` returns a standard
field dataset with output labels `delta_vm` and `delta_u`. It matches rows
by all parameters, not campaign ID, and requires matching input fields and
registered coordinates. It cannot check an undeclared change in the
material model, boundary conditions or unit convention. Fingerprints bind
the two sources; no fine solution is needed at inference.

The control models interpolate 49 coarse or 16 fine cases. The additive
model uses both (65 solves, **not** an equal budget) and interpolates the
fine-minus-coarse residual on the anchor grid. No neural training is
involved. The original worst-stress validation objective chose the
correction (1.57% vs 1.94% coarse and 3.46% fine only); displacement
worsened slightly (0.76% vs 0.61% coarse). On the new confirmation set,
only the winner was scored: 1.28% worst stress and 0.95% worst displacement.
This is agreement with a finer P2 calculation, not an exact continuum
solution or an experiment. The original test partition is not used.

## Does changing the input point cloud change the answer?

```bash
python pipe_sampling.py operator2026/pipe/result.json sampling2026.json
```

For six new pipe thicknesses at 1 MPa, hold the 481 output coordinates per
case fixed and vary the input grid (48, 192, 432, 768 points). Compare with
Lamé at those coordinates, then reorder the input points and repeat. Every
grid must meet the same 10% relative L² limit and the reordering error must
be at most 5e-5. This checks different dense batches, not ragged batches
or unseen topologies. Graph coverage is a geometric prerequisite only; it
does not prove the trained operator is insensitive to source density.

## What changes if we refine the reference mesh?

`python reference_resolution.py resolution-study` runs 27 FEM cases:
three thicknesses or radii per family, each at three nominal mesh sizes
(35, 17.5 and 8.75 mm). For the two-hole plate the spacing stays at
1.2 m. This is a separate sampling study, not a claim about all training
labels. The core convergence certificates check exact probe alignment and
relative changes between the finest two resolutions: 1% for the stress
vector over all probes, 0.5% for displacement and 2% for the sampled stress
maximum. No extrapolated continuum accuracy or minimum order is asserted.
The command keeps failing certificates and exits nonzero on any failure.
For a separate follow-up on all three brackets, run
`python reference_resolution.py bracket-fine --refine-bracket`.
This compares 17.5, 8.75 and 5 mm at the same tolerances. The refinement
ratios differ, so no observed order is available for this second study.
Refining the audit does not retroactively improve the original training set.

## Can a good global score hide a bad reference?

Use the paired development core with the two optional point arrays on
`learning.sampled_field_errors`. The serial producer needs AgentFEM's
finite-element stack and Gmsh. Give it a fresh output directory:

```sh
python registered_probes.py probe-check
python review_probes.py probe-check/result.json --seal <saved-seal>
```

The first command prints a seal and **exits nonzero** if any region
remains unresolved. Retain the complete directory including the arrays
and source snapshots. The second command independently checks that seal
and recalculates the recorded decisions from the arrays with just the core
and NumPy. An empty map means all regions met these limits. A successful
recalculation may instead list unresolved regions. It is not an independent
finite-element solution. Never execute incoming source snapshots.

The 18 solves use plane stress, nominal mesh sizes 35, 17.5 and 8.75 mm,
P2 displacement and continuous projected P1 von Mises stress. Compare
the same ordered probes in metres, not the nearest nodes.

- **Pipe**: 481 probes at three thicknesses. Compare the finest solution
  with [Lamé stresses](https://www.roymech.co.uk/Useful_Tables/Mechanics/Cylinders.html)
  and open-end hoop strain. Require relative Euclidean errors ≤1% for
  stress and ≤0.5% for displacement, plus maximum absolute component
  differences ≤2% of their respective reference peaks. Repeat inside the
  three innermost rings. A rotated vector field is incorrect even when
  all its displacement magnitudes are exact.
- **Bracket**: compare the finest pair on the original 192 probes and
  on each of five rings, 6–96 mm from the corner. Use the same norm
  limits and the pointwise limit for stress. A ring can fail while the
  original probes pass. No extrapolation to a
  [singular corner](https://www.comsol.com/blogs/how-identify-resolve-singularities-model-meshing)
  or claim about a continuum maximum is justified.

These are reference checks, not a training dataset or model contest.
Withhold unresolved labels from acceptance tests. Do not adjust limits
after viewing the results.

### Is the label sensitive to local mesh resolution?

Keep the first seal and use a **new** directory. This follow-up needs
`mesh.generate_graded_gmsh` on the paired core. Run in a fresh serial
process with Gmsh 4.15.2:

```sh
python feature_mesh.py probe-check/result.json --seal <saved-seal> graded
python review_feature_mesh.py graded/result.json --seal <graded-seal> \
    --prior probe-check/result.json --original-seal <saved-seal>
```

The nine new solves keep the sharp corner, loads, projection, sample
locations and thresholds fixed. A [distance-based Gmsh field](https://gmsh.info/doc/texinfo/gmsh.html#t10)
targets 1/100 of the nominal size near the reentrant vertex and both clamp
ends. Each solve is limited to 140,000 triangles. Nine additional **mesh
counts only** provide a cost comparison with the ungraded meshes.

As before, an unresolved decision makes the producer exit nonzero. The
reviewer checks both records offline and returns each bracket's unresolved
regions and finest cell-count ratio. Look at `original` separately from
`all`: the stress peak used to normalize the maximum difference can rise
when adding near-corner probes. An empty list for every ring alone does
not clear the original region. Agreement on two meshes does not establish
an absolute error bound or validate a training label.

### Why record the order of stress recovery?

```sh
python recovery_order.py  # paired core with learning.sampled_field_errors
```

This serial control interpolates exact quadratic bending displacements
on P2 triangles, without solving for equilibrium. The only nonzero stress
component is linear through the depth. Its von Mises equivalent is an
absolute value with a kink at the neutral axis. The script compares a
continuous P1 mass projection of that invariant against projecting the
tensor first, sampling it and then taking the invariant. Inspect the
absolute difference at zero stress, and compare odd meshes with an even
mesh whose vertex row coincides with the neutral axis. This sensitivity
is not a diagnosis of the bracket and does not change its label definition.

The distinction between computing invariants before or after averaging is
also explicit in [Abaqus/CAE](https://docs.software.vt.edu/abaqusv2026/English/SIMACAECAERefMap/simacae-t-resaverage.htm).
This control uses a different recovery operator. Declare
[the ordered operations](../../docs/neural_operators.md#what-does-a-label-mean)
in each field encoding.

## Equal-budget bracket acquisition

`python bracket_acquisition.py bracket-study` starts with five thicknesses.
One policy spends four new solves on disagreement between linear and PCHIP
interpolation; the other bisects the four initial intervals. Both use PCHIP
for the final field predictions. Only then are 16 reserved, half-mesh-size
FEM cases solved. Compare median and worst displacement and stress errors
separately in `bracket-study/comparison.json`. The study compares sampling
policies, not neural architectures. Recovered stress near the re-entrant
corner remains mesh-sensitive.

Use `python bracket_recheck.py bracket-study bracket-recheck` to hold
the original PCHIP fields fixed and change the reference resolution.
The script checks acquisition fingerprints and the five shared initial
samples, replays the original 16 thicknesses and adds 12 separate ones.
The 8.75 and 5 mm meshes use identical probe coordinates. Report the
change in FEM fields alongside both prediction errors. This is a comparison
of two frozen sampling policies, not another selection pass.

## Where did the model fail? When should FEM take over?

```bash
python plate_regions.py study
python pipe_guard.py operator2026/pipe/result.json guard.json
```

The first command replays saved predictions on the **validation** split,
including rejected runs. It checks case and coordinate alignment and reports
errors on each hole's innermost probe ring (18 mm from the wall) and the
remaining probes. Equal peak values do not imply equal peak locations;
inspect `worst_linf` as well as `peak_relative`.

To make local errors a condition of selection rather than a post hoc
diagnostic, keep the coarse and paired sets from the correction example,
then run:

```bash
python plate_campaign.py study regional
python plate_correction.py study --regional
```

The 18 new geometries have different offsets from every earlier partition.
Global stress and displacement limits remain 10% and 5%. In addition,
both inner rings and the remaining probes must separately meet 5% worst
relative L² and 8% maximum pointwise error normalized by each regional
peak for stress. These are example-specific screening limits, not a code
requirement. The new FEM fields are read only for the validation winner;
the decision and region scores are saved in `regional.json`.

### How often does the frozen model stay within a joint error envelope?

With the regional model fixed, use two new independent pseudorandom
streams of uniform geometries. Requires a core with
`learning.calibrate_field_errors`. Do not reuse either stream to tune.

```bash
python plate_campaign.py study calibration
python plate_campaign.py study prospective
python plate_calibration.py study
python plate_resolution.py study
```

The 90% split-conformal score is the worst sampled error divided by
its corresponding global or regional limit. The 59th of 64 calibration
scores sets the bound. In the development run with the **corrected
bilinear interpolator** it was 0.5192, not 51.92% stress error. The
5% local stress L² tolerance thus corresponds to a 2.60% calibrated
bound. Of 40 new FEM comparisons, 37 were inside this joint envelope
and all 40 met the original limits. The three misses were on an inner
ring at smaller radii. This is a marginal result, not a conditional
guarantee or an estimate for optimized designs. The last command
rechecks all eight radii below 0.20 m with half the mesh size as a
post hoc diagnostic, without changing the predictor or its calibration.

### Freeze before a new geometry challenge

Run after the regional comparison. Requires the paired core's
`validation_only` and `objective_regions` options.

```bash
python plate_challenge.py study
python plate_campaign.py study challenge
python plate_challenge.py study --confirm
python plate_mesh_replay.py study
```

The first command freezes the selection, hashes and 48 planned IDs before
running the new cases. The objective is the worse of the two inner rings
on validation, with all prior gates retained. Only the challenger and the
fixed incumbent see the new cases. Each radius band gets 16 geometries;
this is **not** a new estimate of the preceding uniform coverage. The last
command repeats the smallest-radius band at half the reference mesh size.

For this plate, top/bottom reflection preserves the geometry, supports and
traction. Horizontal displacement and equivalent stress are even; vertical
displacement is odd. The validation winner averaged mirrored predictions
of the corrected interpolator, reducing the worst inner-ring stress error
from 3.22% to 3.12%. Do not apply this operation to asymmetric data or
reuse the previous calibration for the modified predictor.

### Does the error bound cover each radius band?

After the challenge confirmation, run the following **once** in a fresh
output directory. Allow for 357 additional FEM solves:

```bash
python plate_bands.py study radius-study
python plate_band_audit.py study radius-study
```

The first script freezes the symmetric predictor, original engineering
limits, all geometry IDs and three radius bands (150–200, 200–300 and
300–350 mm). Each band has independent uniform draws for radius and
spacing. The joint error score is the largest ratio of a probe error
to its declared limit. The 54th smallest of 59 calibration scores gives
each band's 90% split-conformal bound. These are **three separate** bounds,
not simultaneous coverage for an entire design search. The balanced
pooled quantile is a descriptive comparison, not a population guarantee.

All bounds are written before evaluating 60 new geometries per band. The
study passes only if every bound is at most one, all test cases satisfy the
original limits and at least 54/60 fall within their own band bound in
each band. A failed study writes the report and exits nonzero. The audit
checks the saved records and recalculates the errors independently of the
calibration routine. Its per-band binomial intervals condition on the fixed
predictor and thresholds. Do not tune and rerun on the same cases.

### Confidence in each band's coverage

The first stratified experiment tested the marginal rank 54. The small,
middle and large bands covered 55, 52 and 55 of 60 samples. The overall
90% was insufficient: the middle band failed its 54/60 requirement.
Keep that result. To compare a different statistical procedure use a
**new stream** of 357 FEM cases, not the first experiment's labels:

```bash
python plate_tolerance.py study tolerance-study
python plate_band_audit.py study tolerance-study --tolerance
```

This requires a core with `calibrate_field_errors(..., confidence=...)`.
The model, score, sampling laws, limits and test gate stay fixed. With
iid draws within each band and a total risk budget of 5%, the one-sided
nonparametric tolerance limit uses rank 58 of 59 per band. The audit checks
the binomial tail independently and reports the original rank on the same
fresh cases for comparison. A larger bound trades sharpness for coverage:
it does **not** improve the underlying predictor. The tolerance procedure
still fails if any bound exceeds the original error limits. Neither run
supports extrapolation to designs selected by optimizing the surrogate.

### Decide when another FEM solve is necessary

After the tolerance study, run with the paired core exposing
`calibration_id`. Use an unused output directory:

```bash
python plate_screen.py study tolerance-study screening
python plate_screen_audit.py study tolerance-study screening
```

The quantity is **maximum recovered von Mises stress on 192 probes**,
not the boundary maximum. Classify it relative to an illustrative 3.6 MPa
screening level (chosen after observing calibration ranges, not a strength).
The already selected symmetry-corrected interpolation model is frozen. It
is not GINO. Each radius band has 30 new draws at the original 1 MPa load.
The prior regional infinity limits cover all probes. Their maximum times
the calibrated joint ratio gives a relative peak allowance `e`. For
predicted peak `p`, the resulting interval is `[p/(1+e), p/(1-e)]`
because the reference peak is the denominator. Use FEM if the interval
straddles the decision, or the field fails a physical check.

For a **new** policy with a conservative review band, the paired core
provides a batch check:

```python
clear = learning.threshold_clear(intervals, threshold=3.6e6, guard=180_000.0)
```

Both inputs are in Pa here. The example guard corresponds to a ±5% zone
where the FEM arm asks for mesh refinement. It is not a universal error
bound. Even touching the zone requests review. Keep the guard in the
policy revision; never retrofit it into a previously frozen trial. If the
two FEM meshes disagree, report no verdict. The same model may be good
enough for field comparison but inconclusive for a near-threshold design.

Every direct decision is subsequently audited with a new FEM solve; every
fallback is counted separately. The total experiment **does not save solves**.
The direct count estimates which solves could be omitted during later
screening with the same policy. Report mistakes against always using the
predictor, not just against the routed decisions. The audit recomputes
predictions and decisions from frozen sources and archived FEM peak values,
not the FEM fields themselves. Passing the sampled screen is neither a
strength certification nor a conditional error guarantee on selected cases.

### Challenge the decision, then challenge the FEM reference

After screening, with a paired core exposing `calibrated_peak_interval`:

```bash
python plate_critical.py study tolerance-study screening critical
python plate_critical_mesh.py study tolerance-study screening critical
python plate_critical_audit.py study tolerance-study screening critical
```

This deliberately changes the input distribution. Before solving, draw
12 fresh middle-band designs on each side in four windows of predicted
distance from the threshold, normalized by the frozen relative peak
allowance times the threshold. Include the center, just inside, just
outside, and far from the fallback boundary. Keep the original mesh,
screening level and acceptance rules. Solve all 96 for comparison,
including every direct decision. The 36-case half-mesh subset is fixed
beforehand: all 24 near-threshold designs and two from each other cell.
Record changes of classification separately. A match to the original
mesh is not a test of continuum accuracy. This is a challenge set, not
an estimate of real-world abstention rate or population coverage.

Optional retrospective review of the 24 most threshold-adjacent designs:

```bash
python plate_decision_review.py critical mesh-review
```

Before computing any 5 mm fields, record a two-mesh decision using the
17.5 and 8.75 mm results. Abstain when the two classifications differ or
the distance from the finer peak to the threshold is no larger than the
observed change. Compare the remaining classifications with the 5 mm mesh
and report how often a forced 8.75 mm classification would disagree.
This heuristic is tested separately; it does not change the original
screen. The latest mesh is a comparator, not an exact reference. The
review reuses completed rows only with the same plan and checks geometry,
field size and finiteness. A completed report cannot be overwritten.

### Guarded pipe prediction

The pipe example compares GINO with Lamé at nine sentinel points. If their
relative L² exceeds 10%, solve with AgentFEM instead. A mixed batch containing
2.2 MPa bypasses inference for both cases. Check the routed results at 472
disjoint locations with separate 10% surrogate and 1% FEM gates. The 0.214 m
case deliberately replays a known failure. These numbers test routing on a
manufactured check with an available exact solution, not error certification
for arbitrary geometries. FEM fallbacks never count as successful GINO cases.

### Freeze and confirm the two-hole plate comparison

Use a fresh study directory. Generate only development data first:

```bash
python plate_campaign.py study training
python plate_campaign.py study paired
python plate_campaign.py study validation
python plate_train.py study --seed 2026
python plate_campaign.py study calibration
python plate_workbench.py study frozen
```

Keep the printed `plan` ID independently. Only after the plan is frozen,
generate the 40 prospective cases. Replace `PLAN` with that exact ID:

```bash
python plate_campaign.py study prospective
python plate_workbench.py study confirmation --plan PLAN
```

The comparison uses displacement (m) and projected von Mises stress (Pa)
at 192 registered probes per geometry. Global relative L² limits are 5%
and 10%, respectively. Three local regions also constrain stress (5% L²,
8% relative L∞). A failed GINO training gate excludes that candidate;
the winner may be an interpolant. Inspect `confirmation/result.json` for
individual failures and observed coverage of the joint calibration bound.
These are separate checks. If confirmation fails, retain the record and
use fresh confirmation geometries for a changed model.

### Compare actual routed work, not inference latency

The research drivers `plate_workbench.py`, `plate_online.py` and
`plate_online_audit.py` compare repeated fresh processes on **one**
two-hole plate. They require a separate project-owned frozen protocol;
they are not an automatic launch or a general-purpose speed claim.
The development core needs `FieldSignature`, `route_fields` and
`audit_field_decisions`. The timing worker uses a POSIX installation
of both packages. The offline auditor uses only the core and NumPy.

1. Compare candidates on development data. Freeze a qualified model and
   calibration on separate groups. The online example implements only
   the symmetry-aware, paired interpolation candidate, not a neural operator.
2. The reviewer fixes the physical inputs, order of both arms, approval
   limits and newly drawn cohorts **before** solving. Alternate the first
   arm across blocks to reduce drift. Run the same full FE calculation
   whenever screening cannot decide. Account for extra meshes separately.
3. Save every decision, including abstentions and failures. Report process
   elapsed time including startup, references, serialization and shutdown.
   Offline development costs are separate; a model that abstains on
   everything cannot earn prediction credit. A threshold crossing with
   inconsistent mesh evidence remains undecided.
4. Run `python plate_online_audit.py RUN DATA EXPECTED_PLAN_ID REPORT.json`
   with the independently saved plan ID. The audit reads the timing ledger,
   paired rows and frozen calibration, not executable model code. It checks
   the original coordinates, medium-mesh fields and threshold decisions.
   Its direct error fractions apply to answered cases only; all-case raw
   predictor coverage requires a separate replay including routed cases.

See [Kalibera & Jones](https://doi.org/10.1145/2464157.2464160) for
execution-level variation and [interleaving](https://google.github.io/benchmark/random_interleaving.html)
for run-order effects. Neither source establishes a speedup for this problem.

### Audit rare misses, not just mean field error

Use `plate_risk.py` **instead of** the timing run for a prospectively
registered risk trial. It requires the selected symmetric model's training
and paired field datasets and its frozen `calibration.json` as used by
`plate_online.py`. This is a research example, not a small first-run demo.
The project supplies a nonempty study plan and a nonempty JSON array of
previous [radius, spacing] pairs in metres. Include all prior experiments;
the driver also excludes frozen partitions. Use the recorded pins, not
IDs discovered by looking at completed results.

```sh
python plate_risk.py plan DATA TRIAL PROTOCOL.md prior.json
# Review plan.json. Only with permission for up to 960 individual FEM solves:
python plate_risk.py execute TRIAL PLAN_SHA256 --allow-up-to 960
python plate_risk_audit.py TRIAL DATA/calibration.json PLAN_SHA256 COMPLETION_SHA256 report.json
```

The example fixes 480 independent uniform draws (PCG64 12231201, radius
0.15–0.35 m, spacing 1–1.6 m), 12 blocks and no extra guard. Repeating the
same draws is a replay, **not** a new IID trial. Specify a new seed before
any new experiment. Use the same study design and model throughout. Staging
routes without a fallback; the explicit second command separately audits
every geometry on the 17.5 mm mesh and, within ±180 kPa of the 3.6 MPa
probe threshold, on the 11 mm mesh. Do not resume a partial trial as if it
had completed. The reader exits 2 on a valid negative report. Seals protect
local content, not authorship or the completeness of prior data.

A wrong resolved side **or** a probe tolerance violation is a miss. Mesh
inconclusiveness on a direct answer withholds both limits. With
`iid_confidence=0.95`, core reports simultaneous upper limits on direct
misses per direct answer and per request. Require both below 1%, no observed
direct misses, direct share ≥70%, all original probe tolerances and empirical
calibration coverage ≥90% on both direct and raw cases. Report unresolved
and deferred requests separately. This is not a strength criterion, a
continuum error guarantee, a universal model property or a speed benchmark.
Never pool challenge cases, correlated geometries or repeated seeds.

## Reference chart experiment

From this example directory, after creating the default `study/training`
and `study/validation` archives, compare two GINO runs with **the same**
data and seed:

```bash
python plate_chart.py study channel-2026 --centering channel --seed 2026
python plate_chart.py study registered-2026 --centering registered --seed 2026
```

Both use the 192 fixed query coordinates of a plate with 0.25 m hole radius
and 1.30 m centre spacing. The change in each probe position *before*
loading is an input along with radius and spacing. This shift is not the
predicted displacement. The registered variant removes the training
mean per reference point; neither changes the stress recovery or the
reference labels. Compare the validation worst case for **each** output
and failed seeds as well as averages. Do not treat a 10% provider gate
as the downstream plate decision. `plate_chart_review.bind` requires an
accepted training record, trusted seal and split fingerprints to compare
a live model on the same problem as the grid and POD controls.

This is a fixed-topology ablation inspired by the use of geometric
deformations in [Reference Neural Operators](https://proceedings.mlr.press/v235/cheng24c.html),
not an implementation of that paper. The model is
[GINO](https://arxiv.org/abs/2309.00583) on a reference chart, not a
claim of successful transfer to new point sets.
