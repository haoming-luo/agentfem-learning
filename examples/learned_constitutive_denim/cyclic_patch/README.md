# Check a learned material on a reversing path

Can one local law be run in a structure, interrupted after yielding, and
independently reviewed before reuse? This example answers that software
question. It does **not** identify an alloy. The two laws are intentionally
different; neither the difference nor a low tangent error is experimental
validation.

Use the paired AgentFEM build, its FE backend and the companion
constitutive extra. Prepare the pinned expanded bundle as described in
[learned materials](../../../docs/learned_constitutive.md). The runner
does not download weights. Run from this example's parent directory:

```sh
python cyclic_verification.py "$BUNDLE" patch
python cyclic_verification.py "$BUNDLE" history --cycles
```

Use a new directory for each run. For two ranks launch the **first**
command with the same environment's MPI launcher. Keep the entire patch
directory: the two checkpoint indices and all four arrays are sealed.
Have the producer send the printed identifiers to the reviewer separately.
A digest in the same untrusted file is not authentication.

```sh
python cyclic_review.py patch/result.json --seal "$PATCH_PIN"
python cyclic_review.py history/cycles.json --seal "$HISTORY_PIN" --cycles
```

These two reviews need the core, NumPy and this example, not the model,
a solver or the companion runtime. To try one explicit local admission,
use the original material environment. The new journal is **not** a grant
to run any load path. The exercise repeats this one regression, checks
the release before and after the solve, then revokes it. Check the
withdrawal snapshot later without reopening the live journal:

```sh
python cyclic_review.py patch/result.json --seal "$PATCH_PIN" --exercise "$BUNDLE" drill
python cyclic_review.py patch/result.json --seal "$PATCH_PIN" --retired drill/retired.json "$RETIRED_HEAD"
```

## What is held fixed?

- Small strain, SI, homogeneous 1 m cube, transverse faces free except for
  normal symmetry on the three low faces. Prescribe axial strain
  0 → 0.0032 → −0.0024 → 0.0016, four equal increments per leg. The
  1 m² loaded face makes the axial reaction in N numerically equal to the
  stress in Pa. Prescribed strain does **not** imply zero lateral strain.
- E = 190 GPa, ν = 0.30, initial yield 280 MPa. Isotropic J2 uses a separate
  scalar return with H = 1.4 GPa. The learned comparison uses a **same-law**
  mixed-control material point. The latter checks assembly, not the true
  constitutive relation. Require the analytical elastic start, all reactions
  and opposing supports, zero transverse stress to tolerance, no warning,
  non-decreasing PEEQ, an out-of-domain refusal, and restart from station 4.
  Thresholds are executable in [protocol.py](protocol.py).
- Central differences perturb only current tensor strain, at stations 1,
  4 and 8. Equivalent models need not have equivalent algorithmic tangents.
  For a scalar plastic root R(p,ε)=0 away from the switch, use
  dp/dε = −R,ε / R,p, including the actual inner direction iterations.
  Differentiating a frozen Boolean root-search path misses this term.
  See [Blondel et al.](https://arxiv.org/abs/2105.15183),
  [implicit roots](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_root.html)
  and [PyTorch JVP](https://docs.pytorch.org/docs/stable/generated/torch.func.jvp.html).
  This is a first derivative, not a derivative through solver decisions.
- A separate 16-loop history uses 0 → 0.00175 → 0 → −0.00175 → 0 with
  three and six subintervals per quarter. Ordered
  [trapezoids](https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html)
  give signed stress work per volume, **not** pure dissipation. Check drift
  at common return phases. Even nearly identical stresses at shared knots
  may hide integration error across yield. The comparison is diagnostic:
  it cannot grant deployment, select a winning material or refit a model.
