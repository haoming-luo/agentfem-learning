# Which four simulations should we buy next?

An internal comparison of fixed, coverage and disagreement-based acquisition.
Use a recent AgentFEM core with `Campaign.input_manifest()`,
`campaigns.read_records` and `learning.sampled_field_errors` and the matching
Learning package. Install them in a DOLFINx + Gmsh environment. No neural
runtime, weights or test labels are required to choose a batch. This experiment
uses a fixed Gaussian kernel regressor, not a GINO benchmark.

Run from a clean source copy. Both studies check for the campaign reader
and regional scoring before starting any solves. If the check fails, use
the matching development core; do not substitute a global-only error.
Keep the original scripts **and both wheels** with each run. Script hashes
and model identities can change even when release numbers do not. Replay
an earlier study in its original environment rather than editing its pins.

From this directory, in a fresh serial process:

```sh
python acquire.py run
# Retain the printed prediction digest separately. Then, only if authorized:
python review.py run --pin <prediction-digest> --solve
# Re-evaluate the frozen run offline without solving or writing anything:
python review.py run --pin <prediction-digest>
```

The first command requests **168 training FEM jobs**. An incomplete acquisition
can be continued with the same command and inputs. Preserve the directory and
all prior records. The second command replays the choices, validates the field
archives and refits all nine predictors before requesting **40 references and
8 mesh checks**. Do not run two writers in one directory. Keep a separate
copy of both the prediction and review digests: local hashes do not establish
authorship. Reproduction assumes the same packages, implementation files and
numerical environment. A changed setup needs its own run.

## What to look at

- `coupon.py`: change the physical problem here, not in the selector. A
  clamped plate is pulled on the right at 1 MPa. Two voids have independently
  drawn radii and center spacing. All 192 probes follow the boundaries; the
  first ring on each side is 18 mm outside the wall along polar rays. Results
  are plane-stress P2 displacements and P1-projected von Mises stress.
- `design.py`: 3 paired seeds. Each starts from 8 identical labels within
  seed. Four rounds add 4 labels each. Fixed follows draw order, coverage
  spreads out in input space, guided also uses disagreement among three
  kernel lengths. The trained predictor is identical in form across arms.
  A credit buys one fine solve, **not** a fixed amount of wall time. Shared
  seeds and duplicate selections must be accounted for in costs.
- `acquire.py`: the persistent records are native Campaign outputs.
  `receipt.json` binds each adaptive decision to the score table, design space
  and observed dataset. The reviewer reconstructs the table without labels
  from future rounds. This is a reproducible local workflow, not a security
  boundary for running untrusted third-party code.
- `review.json`: read `groups.circle` (new parameters) separately from
  `groups.ellipse` (new shape, same hole count). The latter deliberately
  substitutes equivalent-area radii, not an authorized online prediction.
  `ratio` is the largest error **divided by its own allowance**. A case must
  pass all checks: probe relative L2 at most 5% displacement and 10% stress,
  plus regional stress L2 at most 5% and Linf at most 8% on each inner ring
  and the other 144 probes. Relative Linf uses the regional reference
  maximum. Neither metric certifies a continuous maximum.
- Check `mesh` first: compare h=.0175 m to h=.011 m on a fixed four per
  group. Failure leaves the group unresolved. `strict_wins` only credits a
  strategy that never loses pass count or worsens the worst ratio and strictly
  lowers the median across both groups in every seed. This is descriptive,
  not a statistical superiority test or a release gate.

For the generic interface, limits on reserved groups and related literature,
see [operator acquisition](../../docs/neural_operators.md#more-than-one-design-variable).

Next: [Does a coarse solve earn its place?](FIDELITY.md) compares three
equal-credit designs and a lower-cost raw FEM baseline on fresh cases.
