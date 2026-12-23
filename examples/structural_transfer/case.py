"""Small-strain plane-stress transfer: two holes, L bracket, quarter pipe."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import gmsh
import numpy as np
import ufl
from agentfem import fields, mesh, models, results, studies
from agentfem.constitutive import elasticity
from mpi4py import MPI


def geometry(family, size, h, *, spacing=1.2):
    """Return body and material-following probes. Dimensions in metres."""
    if not 0.15 <= size <= 0.35 or not 0.005 <= h <= 0.12:
        raise ValueError("Outside the geometry/mesh envelope.")
    cad = gmsh.model.occ
    theta = np.arange(24) * np.pi / 12
    if family == "plate":
        body = cad.addRectangle(0, 0, 0, 3, 1)
        if not 1.0 <= spacing <= 1.6:
            raise ValueError("Outside the plate spacing envelope.")
        centers = [(1.5 - spacing / 2, 0.5), (1.5 + spacing / 2, 0.5)]
        holes = [(2, cad.addDisk(x, y, 0, size, size)) for x, y in centers]
        probes = [
            np.array([x + r * np.cos(t), y + r * np.sin(t)])
            for x, y in centers
            for r in np.linspace(size + 0.018, 0.46, 4)
            for t in theta
        ]
    elif family == "bracket":
        body = cad.addRectangle(0, 0, 0, 2, 2)
        holes = [(2, cad.addRectangle(size, size, 0, 2, 2))]
        probes = [
            (x * size, y)
            for x in np.linspace(0.1, 0.9, 8)
            for y in np.linspace(0.025, 1.975, 12)
        ]
        probes += [
            (x, y * size)
            for x in np.linspace(size + 0.025, 1.975, 12)
            for y in np.linspace(0.1, 0.9, 8)
        ]
    elif family == "pipe":
        disk = cad.addDisk(0, 0, 0, 1, 1)
        rect = cad.addRectangle(0, 0, 0, 1, 1)
        body = cad.intersect([(2, disk)], [(2, rect)])[0][0][1]
        holes = [(2, cad.addDisk(0, 0, 0, 1 - size, 1 - size))]
        probes = [
            (r * np.cos(t), r * np.sin(t))
            for r in np.linspace(1 - size + 0.015, 0.985, 8)
            for t in np.linspace(0.025, np.pi / 2 - 0.025, 24)
        ]
    else:
        raise ValueError("Unknown structural family.")
    surfaces, _ = cad.cut([(2, body)], holes)
    cad.synchronize()
    gmsh.model.addPhysicalGroup(2, [tag for dim, tag in surfaces])
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h * 0.5)
    gmsh.model.mesh.generate(2)
    return mesh.import_gmsh_model(gmsh.model, MPI.COMM_SELF, gdim=2).domain, np.asarray(probes)


def solve(family, size, load, h=0.07, *, queries=None, spacing=1.2):
    if gmsh.isInitialized():
        raise RuntimeError("Run in a fresh process, not inside an active CAD session.")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(family)
        domain, points = geometry(family, size, h, spacing=spacing)
    finally:
        gmsh.finalize()
    if queries is not None:
        points = np.asarray(queries, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Expected finite planar coordinates.")
    study = studies.static_solid(dimension=2, assumption="plane_stress")
    model = models.create(study=study, mesh=domain, name=family)
    u = model.field(fields.displacement(domain, degree=2))
    mat = elasticity.isotropic_elastic(young=210e9, poisson=0.3, density=7800.0)
    model.material(mat)
    if family == "pipe":
        model.fix(u, on=mesh.face(domain, axis="x", value=0.0, tag=1), component="x")
        model.fix(u, on=mesh.face(domain, axis="y", value=0.0, tag=2), component="y")
        inner = mesh.boundary(
            domain, lambda x: np.isclose(np.hypot(x[0], x[1]), 1 - size), name="inner", tag=3
        )
        model.pressure(load, on=inner)
    elif family == "plate":
        model.fix(u, on=mesh.face(domain, axis="x", value=0.0, tag=1))
        model.traction((load, 0.0), on=mesh.face(domain, axis="x", value=3.0, tag=2))
    else:
        model.fix(u, on=mesh.face(domain, axis="y", value=2.0, tag=1))
        model.traction((0.0, -load), on=mesh.face(domain, axis="x", value=2.0, tag=2))
    result = model.step(target=u).solve_result()
    if result.status != "completed":
        raise RuntimeError(result.status)
    s = elasticity.stress(u.value, mat, study=study)
    vm = ufl.sqrt(s[0, 0] ** 2 - s[0, 0] * s[1, 1] + s[1, 1] ** 2 + 3 * s[0, 1] ** 2)
    recovered = results.project(vm, domain=domain, family="Lagrange", degree=1, name="VM_P1")
    disp = results.sample_points(u.value, points).reshape(len(points), 2)
    stress = results.sample_points(recovered, points).reshape(-1)
    if not (np.isfinite(disp).all() and np.isfinite(stress).all() and np.max(stress) > 0):
        raise ValueError("Invalid field.")
    return points, disp, stress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--h", type=float, default=0.07)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--blind", action="store_true")
    parser.add_argument("--family", choices=("plate", "bracket", "pipe"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for family in [args.family] if args.family else ("plate", "bracket", "pipe"):
        rows = []
        sizes = np.linspace(0.15, 0.35, 21)
        if args.smoke:
            sizes = [0.25]
        if args.blind:
            sizes = [0.157, 0.201, 0.249, 0.287, 0.329]
        for size in sizes:
            for load in (1.5e6,) if args.blind else (1e6, 2e6):
                start = perf_counter()
                p, u, s = solve(family, size, load, args.h)
                rows.append((size, load, p, u, s, perf_counter() - start))
            if args.blind:
                continue
            np.testing.assert_allclose(rows[-1][3], 2 * rows[-2][3], rtol=1e-6, atol=1e-12)
            np.testing.assert_allclose(rows[-1][4], 2 * rows[-2][4], rtol=1e-5, atol=0.1)
        data = {
            k: np.stack(v)
            for k, v in zip(
                ("size_m", "load_Pa", "points_m", "u_m", "vm_recovered_Pa", "seconds"),
                zip(*rows),
                strict=True,
            )
        }
        np.savez_compressed(args.output / f"{family}.npz", **data, h_m=args.h)
        print(
            json.dumps(
                {
                    "family": family,
                    "cases": len(rows),
                    "seconds": sum(data["seconds"]),
                    "max_vm_Pa": data["vm_recovered_Pa"].max(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
