# Can a model reduce the cost of a finite-element solve?

For a second study with a neural coefficient model, changed grids and
an insulated or traction-free hole, see [transfer and replay](transfer.md).

Here every answer comes from the **fine** solver. Compare five starts for
the same eight load positions: zero free DOFs, the previous answer, a
coarse-grid solution, and rank-eight POD with linear or Gaussian kernel
interpolation. The first previous-answer query is cold. Observe both the
field and the left-edge resultant. A reduction in iterations can still
lose on wall time.

Use the paired workbench builds, DOLFINx 0.11, real double PETSc and
one process. This example has no PyTorch dependency. From this directory:

```sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python study.py run/result.json
python audit.py run/result.json
```

Use a new output file for each run. The offline audit checks the result
seal, producing script digest, planned split, solver and attempt evidence,
reported tolerances, cost sums, ratios and decision. It never imports
the producing script; specify `--source` to compare another saved copy.
It cannot prove that a file's author actually ran the benchmark, validate
the continuum solution or reconstruct fields from summaries.

## What varies

A moving nodal Gaussian source of unit amplitude, standard deviation
0.16 m at (s, 0.5 m), heats a 1 m square or acts vertically downwards as
a body force. The left edge has zero temperature rise or zero displacement.
All other edges are insulated or traction free. Use scalar conductivity
10 W/(m K), or plane strain with E = 1 MPa, Poisson ratio 0.3. The examples
are independent; no thermal expansion enters either solve. The fields use
P1 triangles (56 subdivisions per axis; coarse 14). The coarse mesh covers
the **same square**. Do not generalize this transfer to holes or local
material interfaces. Layout hashes check nodal order on this fixed mesh.

Eleven uniform positions from 0.2 to 0.8 m train both POD fits. Eight other
positions inside the range are visited in ascending order. For custom data:

```python
from agentfem_learning.reduced import PODInterpolator

model = PODInterpolator.fit(positions, snapshots, rank=8, length_scale=0.075)
values = model([0.428])[0]
revision = model.summary()["revision"]
```

Snapshots have one leading sample axis and must already have consistent
units, component order and physical layout. The Gaussian length is in
the units of the scalar parameter. Omit it for piecewise linear interpolation.
The retained fraction describes the centered snapshot matrix, not measured
error on new cases. Do not interpret the data and recipe fingerprint as
a signature of the environment, physical layout or model owner.

## Cost and acceptance

Each arm starts with fresh prepared operators. Five cyclic rotations
per physics include mesh and operator setup, RHS updates, inference,
transfer, solves, residual checks and PETSc cleanup. Timing excludes
process startup, training, untimed independent cold references, comparison
and publication. The solver is CG/Jacobi throughout. The residual tolerance
is max(1e-12, 1e-9 times the RHS norm), not relative to the initial error.
An explicit retry after numerical rejection is charged to the candidate.
Final field and support resultant must separately agree with a cold solve
to 1e-6 in relative Euclidean norm, not an integrated continuum norm.

For the stronger timing flag a POD route must beat each non-POD arm on
**both** physics in **every** paired round. This is descriptive, not a
statistical confidence interval. The break-even calculation divides snapshot
and fit cost by the median eight-query saving against the fastest non-POD
median (rounded up; null if no saving). It assumes independent similar
batches with fresh setup; it does not measure deployment or scalability.
Do not enable a start by default based on this small CPU experiment.

## References

- [PETSc convergence](https://petsc.org/release/manualpages/KSP/KSPConvergedDefault/)
  and [preconditioning side](https://petsc.org/release/manualpages/KSP/KSPSetPCSide/).
- [DOLFINx FEM interpolation](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/generated/dolfinx.fem.html)
  and [point ownership](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/generated/dolfinx.geometry.html).
- [Neural Operator Warm Starts](https://arxiv.org/abs/2511.02481) motivates
  testing learned starts against numerical ones. This is a reduced-order
  baseline, not a neural operator implementation or reproduction.
