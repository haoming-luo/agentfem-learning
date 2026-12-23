# A learned start on three grids

The goal is a **finite-element answer** with the same discrete accuracy as a
cold solve. Test the idea twice: first move the load, then remesh or cut a
hole. Changing the material domain changes the boundary-value problem. No
network prediction is used as the answer on any grid.

## Run, review, replay

Use the paired workbench builds (core with `learning.nodal_output`,
`fields.nodal_transfer`, and `results.audit_linear_solve`; companion with
`PODBasis`). Use single-process DOLFINx 0.11, real double PETSc, NumPy
and CPU PyTorch 2.x. From this directory, choose two new run directories:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python transfer.py first
python transfer.py second
python audit_transfer.py first/result.json --output first/summary.json
python audit_transfer.py second/result.json --output second/summary.json
python replay_transfer.py first/result.json first/independent.json
```

- **Run** trains two small networks; the sources and all five starts are
  fixed in advance. Each directory contains a sealed `result.json` and two
  numeric NPZ artifacts. They include **training fields and weights**;
  keep them local when either is private. For an exchange without weights,
  use the [answer-only starter](../field_review_kit/README.md) instead.
- **Review** uses only the paired core and NumPy. It compares producer
  digests (use `--sources DIR` for an archived copy), model and training
  identities, physical layouts, coverage, stops, retry charges, times and
  cold-reference agreement. It also reconstructs the regular-grid seed
  norm from the network parameters and checks a necessary triangle
  inequality. It does not execute the producer, reconstruct test fields or
  prove the recorded simulation took place. Use trusted local archives.
- **Replay** rebuilds twelve *regular-grid* cold solves with independent
  weak forms in UFL, the same FEM backend and a NumPy evaluation of the
  saved tanh network. It imports neither the benchmark producer nor the
  companion or Torch. It checks agreement of seed error magnitudes to
  1e-5 absolute (float32 kernels may differ), the support balance against
  the applied nodal load integral to 1e-6 relative and the original
  discrete residual tolerance. A different DOF ordering fails closed.
  It does not rerun timing or independently validate the continuum physics.

## Bring your own regressor

A learned field can be represented by a small vector of coefficients.
Keep units, component order and spatial layout fixed. Fit on training
snapshots **only**; compressing the test set into the basis leaks labels.

```python
from agentfem_learning.reduced import PODBasis

space = PODBasis.fit(training_fields, rank=8)  # (cases, components, nodes)
coefficients = space.encode(training_fields)   # (cases, 8)
regressor.fit(training_inputs, coefficients)
prediction = space.decode(regressor.predict(new_inputs))
```

The decoder includes the training mean. Projection uses the Euclidean
metric on aligned samples, not a mass-weighted integral. For multiple
outputs choose compatible units/scales before compression. Preserve the
decoder and `space.fingerprint` with the model: recomputing an SVD with the
same rank does not guarantee identical signs or mode order. If also testing
a `PODInterpolator` baseline, use its `.space` to share the very same basis
and call `encode` on original-order training fields. Kernel interpolation
weights are **not** training coordinates.

See `train` in [transfer.py](transfer.py) for binding either candidate to
the same AgentFEM `FieldSignature`. Use `nodes.predict` in the original
space. For a different mesh, let `fields.nodal_transfer` explicitly check
point coverage before a new linear solve. Reuse one plan per fixed mesh
pair, copying each prediction into its source buffer. The transfer checks
points, not whole elements, field units, material validity or conservation.
It cannot transfer crack-side values, stress history or state variables.

## What to compare

A unit square in metres, fixed on the left, has a Gaussian source of unit
peak at (s, 0.5) with standard deviation 0.16. Use a nodal P1 interpolant
for volumetric heating (W/m³, k=10 W/(m K), temperature rise in K) or a
downward body force (N/m³, plane strain, E=1 MPa, ν=0.3, displacement in m).
Other boundaries are insulated or traction-free. The regular mesh has
32 divisions per side. The other two have 48 divisions and deterministic
interior perturbations ≤0.12 cell widths per coordinate. One removes the
central square (3/8,5/8)²; its edges remain aligned. The coarse competitor
uses 16 divisions on each target's actual domain. All are triangles.

Seventeen training positions spanning [0.2, 0.8] m on the intact regular
grid feed a shared rank-eight POD. Compare piecewise linear coefficient
interpolation with a two-layer tanh network (32 units per hidden layer,
Adam, 1,500 full-batch epochs, step 0.005, seed 20261223). The network
operates in float32, decoding and FEM in float64. The other three starts
are zero free DOFs, the preceding accepted solution (first query cold) and
the coarse solution. All six test positions are unseen. In the hole case
the model answers **only for the intact square**, then the restricted field
is tested as a guess on a different domain. No topology generalization claim.

Use CG/Jacobi on identical fine grids with 2,000 iterations per attempt
and the same RHS-relative tolerance: a positive solver reason and
`||A x − b|| ≤ max(1e-12, 1e-9 ||b||)`. Explicit one-time zero retry only
after numerical rejection of a proposed start. Recheck errors of the final
field and support resultant separately against an independent cold solve,
both ≤1e-6 relative Euclidean. Seed error is measured before correction.
This is not a local stress bound or an integrated continuum error.

Five cyclic rotations per problem/target. Each measured six-query block
includes fresh mesh, operator and transfer setup, RHS, model checks and
prediction, necessary copies, interpolation, solution, true residual,
retries and explicit resource closure. Reference generation, a diagnostic
copy for comparing the seed, observation comparisons and publication fall
outside the online timer. Training, batching checks and reference creation
are separate before the paired rotations and may warm up compilation caches.
The stage medians need not sum to the median total. A preloaded win requires
beating **every** alternative in **every** round, problem, target and repeat;
end-to-end benefit would also require amortizing startup, training and I/O.
Do not choose a method based only on iteration count.

## Methodological references

- [Hesthaven & Ubbiali, non-intrusive POD-NN](https://files01.core.ac.uk/download/pdf/148033889.pdf):
  separate coefficient learning from field reconstruction.
- [Eshaghi et al., NOWS](https://arxiv.org/abs/2511.02481v4):
  retain the iterative solver. This exercise is a reduced-basis surrogate,
  not a neural-operator implementation or a reproduction of their timings.
- [DOLFINx submeshes](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/generated/dolfinx.mesh.html#dolfinx.mesh.create_submesh),
  [NumPy SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)
  and [numeric archive loading](https://numpy.org/doc/stable/reference/generated/numpy.load.html).
