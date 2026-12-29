# Which model made this prediction?

An engineer upgrades a conduction surrogate, withdraws the upgrade during
a drill and explicitly reinstates the first version. A reviewer only needs
the archived result, two trusted pins, the paired AgentFEM core and NumPy.
No weights, network, live journal, companion or FEM backend are needed to
review it.

## Compare two fidelities under a fixed budget

With AgentFEM 0.6.2, Learning 0.1.2 and DOLFINx, run:

```sh
python multifidelity.py paired
```

This explicitly buys **41 cheap midpoint solutions, 9 training FEM solves
and 21 evaluation FEM solves**. Five initial FEM cases seed two batches
of two, ranked by model disagreement and distance. The coarse model uses
eight constant conductivity cells. The fine model uses Q1 elements on a
128 × 16 strip. Both report temperature rise at the same 65 positions.
Compare fine-only POD against a coarse POD plus learned residual. Selection
uses four gradients; calibration uses 199 and confirmation uses another
200, checked by independent heat-flux integration. These published designs
are regression examples; replace all holdouts for new scientific claims.

Each of three timing repeats includes three checked direct queries and
two online FEM fallbacks, versus five separate checked FEM solutions.
Inspect `paired/result.json` for acquisition and timing summaries,
`evaluation.json` for errors, and `repeat-*/result.json` for per-run
evidence. Timings include case generation, fitting and review as preparation,
but exclude interpreter startup and final export. Keep the seal separately.
These five fixed requests do not support IID claims. See the
[recovery and audit contracts](../../docs/workbench.md#repeated-acquisition).

## Train, review, then route

From this folder, use AgentFEM-Learning 0.1.2 with AgentFEM 0.6.2
and DOLFINx. Each directory must be new. See the [API guide](../../docs/workbench.md).

```sh
python active.py pilot
python compare_sampling.py
python active.py timing --measure
```

`active.py` fits POD and kernel regression to five Q1 solves, plans and
explicitly buys four more, then checks against independent heat-flux
quadrature at 65 probes. Validation, calibration and confirmation use 4,
199 and 200 separate gradients. These are public synthetic examples, not
independent industrial validation. The timing mode additionally authorizes
two online references instead of one, plus five checked baseline solves.
The clock excludes process startup and final disk export. Compare repeated
processes before making performance claims. `compare_sampling.py` is a
separate diagnostic: three initial designs, nine training solves per arm,
two fitters, validation only. The coverage and disagreement arms share
their initial five solutions.

The pilot leaves a query deferred. Keep the printed `seal` and `run_id`
separately as `SEAL` and `RUN`. This optional drill explicitly approves
**one more** solve in a separate controller. The target is another local
process, not an SSH host. Only the FEM project and parameter are staged.

```sh
python deferred.py pilot prepare --seal "$SEAL" --run "$RUN"
# Retain the printed controller ID as LEDGER. Only the next line authorizes a solve.
python deferred.py pilot approve --seal "$SEAL" --run "$RUN" --ledger "$LEDGER"
python deferred.py pilot recover --seal "$SEAL" --run "$RUN" --ledger "$LEDGER"
python deferred.py pilot inspect --seal "$SEAL" --run "$RUN" --ledger "$LEDGER"
```

Approval returns a receipt, not scientific acceptance. Recovery reconnects
without paying twice. Inspection needs only the local publication and
unchanged project and ledgers. A modified project, stale release or wrong
request is a refusal. The historical pilot remains incomplete; its cost
comparison is never retroactively approved. Never reset the ledger to retry.

## Switch and roll back

Use the same pair of wheels (core with `learning.ModelReleases`,
companion with `PODInterpolator`). From this folder choose a new directory:

```sh
python run.py rod
```

Retain the printed **head** and **seal** separately. `rod/project.sqlite`
is local operating state; do not put it on a shared drive or replace it
with an old copy. Copy just `rod/result.json` to a local review directory
after checking the metadata is appropriate for that audience. Never send
private projects or their runtime metadata without permission.

```sh
python replay.py rod/result.json --head <recorded-head> --seal <recorded-seal>
```

The first and last rows should identify the same model and return exactly
the same end rise, but have different policy heads. The middle row is
now withdrawn. No historical row grants permission to use a model today.
The replay checks the manifest, event chain, candidate, calibration,
held-out scores and the actual 65 archived predictions per release.

## Physical check

A one-metre rod has zero temperature rise at the left, constant
`k T' = 100 W/m²` and conductivity `k(x) = 10 (1 + a x/L) W/(m K)`.
The author fits two deterministic centred POD interpolants (9 snapshots,
rank 2; 17 snapshots, rank 3) to the analytical integral of the gradient.
Each has separate validation, calibration and prospective groups. The
reviewer independently integrates the gradient by an eight-point
[Gauss rule](https://numpy.org/doc/stable/reference/generated/numpy.polynomial.legendre.leggauss.html)
on each probe interval at a new parameter `a=0.1173`. Relative field
Euclidean and relative peak errors must each stay below or equal to
0.2%. This small deterministic exercise is not a population guarantee,
proof of speed, or a validation of general geometry.

The example colocates author and reviewer for convenience. Real approvals
must use reviewer-owned labels, implementation identities, policy and
external pins. On withdrawal the active slot stays empty until the reviewer
rechecks an earlier admission. Replays from the [answer-only kit](../field_review_kit)
can be scored but never used as live model revisions. See the paired
core's `docs/ai_native_learning.md` for the controller's trust boundaries.


## Five requests, one reference call

Use the paired core with `learning.field_run_summary` and choose a new
output directory. No remote job or model service is involved.

```sh
python field_run.py batch
agentfem show batch/result.json
agentfem show batch/result.json --summary --json
agentfem verify batch/result.json --evidence
```

Three requests are within the admitted interval. Two are beyond it. The
first of these gets the single allowed reference call; the last is deferred.
No zero profile stands in for it. The default reference uses the eight-point
quadrature above. With the finite-element stack and viewer installed, try:

```sh
python field_run.py strip --fem --view
agentfem-view strip/result.json
```

The serial finite-element reference uses the **same physics** on an
insulated 1 × 0.125 m strip, a 128 × 16 Q1 grid, the position-dependent
conductivity, zero left rise and 100 W/m² inward right flux. The viewer
shows the 65 centreline samples of each available answer, not the FE mesh.
Open **Result details** for the cohort. Choose a point array to see a
temperature-rise profile (K). The four curves also live in the JSON
histories; `metadata.rod_cases` links them to request IDs and coefficients.
Numbers in the array names are the input coefficient times 10,000.

Read the four lines independently:

- **Recorded run** — 3/5 direct, one reference, one deferred. A completed
  routing job is not five completed solves.
- **Reference calls** — one attempt allowed and spent. Independent checks
  are additional work, not part of that allowance.
- **Direct checks** — two prespecified answers are compared to quadrature
  using relative Euclidean and peak errors ≤ 0.002. The third is unreviewed.
  The optional FE reference is also compared to quadrature separately.
- **Holdout** — group counts from the earlier 24-group test of this
  particular model. Exceeding the calibration bound need not mean exceeding
  the physical error limits. Neither is an error estimate for a new case.

For offline review, keep the printed seal and run ID separately. Copy the
manifest and, only for `--view`, its `probes.vtu` together. From the copy:

```python
from agentfem import learning, provenance

saved = provenance.read_verified_manifest("result.json", expected_seal=trusted_seal)
brief = learning.field_run_summary(saved["metadata"]["field_run"], expected_run=trusted_run)
print(brief["counts"], brief["unresolved"])
```

This checks recorded evidence. It does not authenticate the sender, grant
new reference calls or certify the fields. The example makes no external
validation or speed claim.
