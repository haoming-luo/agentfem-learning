# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""One writer per environment. Export only physical samples at known points."""

import argparse
import json
from pathlib import Path

import numpy as np
from question import POINTS, PUBLIC, SPEC, inputs


def triangles(nx, ny, points, loads):
    import skfem as fem
    from skfem.models.poisson import laplace

    grid = fem.MeshTri.init_tensor(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
    space = fem.Basis(grid, fem.ElementTriP1(), intorder=8)
    matrix = 10 * laplace.assemble(space)
    sampling = space.probes(points.T)
    fixed = space.get_dofs()
    rows = []
    for b in loads:

        @fem.LinearForm
        def power(v, w, b=b):
            px, py = np.pi * w.x
            return 100 * np.pi**2 * (2 * np.sin(px) + 5 * b * np.sin(2 * px)) * np.sin(py) * v

        rhs = power.assemble(space)
        rise = fem.solve(*fem.condense(matrix, rhs, D=fixed))
        free = space.complement_dofs(fixed)
        if np.linalg.norm((matrix @ rise - rhs)[free]) > 1e-10 * np.linalg.norm(rhs[free]):
            raise ValueError("Free equation residual exceeded the independent solve tolerance.")
        rows.append(sampling @ rise)

    return np.stack(rows), f"scikit-fem:{fem.__version__}:tri-p1"


def rectangles(nx, ny, points, loads):
    import agentfem
    import dolfinx
    import ufl
    from agentfem import constitutive, fields, mesh, models, results, solvers, studies
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Run this serial comparison once, not on multiple ranks.")
    domain = mesh.rectangle(
        (0.0, 0.0), (1.0, 1.0), (nx, ny), cell_type="quadrilateral", comm=MPI.COMM_SELF
    )
    model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
    rise = model.field(fields.temperature(domain, degree=1, value=0.0))
    model.material(
        constitutive.thermoelastic(
            young=1e6,
            poisson=0.3,
            density=1,
            thermal_expansion=0.0,
            conductivity=10.0,
            specific_heat=1.0,
            reference_temperature=300.0,
        )
    )
    for i, (axis, value) in enumerate((("x", 0), ("y", 0), ("x", 1), ("y", 1))):
        model.prescribed_temperature(
            rise, 0.0, on=mesh.face(domain, axis=axis, value=float(value), tag=i + 1)
        )
    amplitude = dolfinx.fem.Constant(domain, 0.0)
    x, y = ufl.SpatialCoordinate(domain)
    source = (
        200
        * np.pi**2
        * ufl.sin(np.pi * y)
        * (ufl.sin(np.pi * x) + 2.5 * amplitude * ufl.sin(2 * np.pi * x))
    )
    model.heat_source(source, measure=ufl.dx(metadata={"quadrature_degree": 8}))
    step = model.step(
        target=rise,
        solver_options=solvers.LinearSolverOptions(
            ksp_type="cg", pc_type="jacobi", rtol=1e-11, atol=1e-13, max_it=2000
        ),
    )
    rows = []
    for b in loads:
        amplitude.value = b
        step.solve_result(start=solvers.LinearStart())
        rows.append(results.sample_points(rise.value, points).ravel().copy())
    source_id = f"agentfem:{agentfem.__version__}:dolfinx:{dolfinx.__version__}:quad-q1"
    return np.stack(rows), source_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("external", "agentfem"))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--swap", action="store_true", help="negative control: sample y,x as x,y"
    )
    args = parser.parse_args()
    if args.swap and args.solver != "external":
        parser.error("Use --swap with external.")
    args.output.mkdir(parents=True)
    request = inputs(PUBLIC)
    sample = POINTS[:, ::-1].copy() if args.swap else POINTS
    pins = []
    for level in range(2, 3) if args.swap else range(3):
        if args.solver == "external":
            writer, nx, ny = triangles, 13 << level, 11 << level
        else:
            writer, nx, ny = rectangles, 12 << level, 10 << level
        rows, source = writer(nx, ny, sample, request["b"])
        revision = f"{source}:{nx}x{ny}:v1" + (":swapped" if args.swap else "")
        data = SPEC.submit_samples(request, {"rise": rows}, revision=revision)
        data.write(args.output / str(level))
        pins.append(data.fingerprint)
    print(json.dumps(pins))


if __name__ == "__main__":
    main()
