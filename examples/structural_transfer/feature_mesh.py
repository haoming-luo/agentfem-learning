# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Compare local refinement with the *same* physical probes on the sharp bracket."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from agentfem import provenance, results
from registered_probes import LEVELS, LOAD, SIZES, stations
from review_feature_mesh import CELL_LIMIT, assess, baseline, requested_size


def build(size, h, *, graded):
    import gmsh
    from agentfem import mesh
    from case import geometry
    from mpi4py import MPI

    if gmsh.isInitialized():
        raise RuntimeError("Use a dedicated meshing process.")
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        model = gmsh.model
        model.add("bracket")
        if not graded:
            # No extra solves. Count cells on the previous geometry route.
            original, _ = geometry("bracket", size, h)
            return original, None
        cad = model.occ
        body = cad.addRectangle(0, 0, 0, 2, 2)
        cut = cad.addRectangle(size, size, 0, 2, 2)
        surfaces, _ = cad.cut([(2, body)], [(2, cut)])
        cad.synchronize()
        model.addPhysicalGroup(2, [tag for dim, tag in surfaces if dim == 2])
        corners = [(size, size, 0), (0, 2, 0), (size, 2, 0)]
        tags = []
        for point in corners:
            found = [
                tag
                for _, tag in model.getEntities(0)
                if np.allclose(model.getValue(0, tag, []), point, rtol=0, atol=1e-10)
            ]
            if len(found) != 1:
                raise ValueError("Missing or ambiguous corner.")
            tags.append(found[0])
        recipe = mesh.generate_graded_gmsh(point_tags=tags, **requested_size(h))
        domain = mesh.import_gmsh_model(model, MPI.COMM_SELF, gdim=2).domain
        return domain, recipe
    finally:
        gmsh.finalize()


def measure(domain):
    from agentfem import mesh

    count = mesh.summarize_mesh(domain).global_cells
    if count > CELL_LIMIT:
        raise RuntimeError(f"{count} cells exceed the preflight cap {CELL_LIMIT}.")
    quality = mesh.audit_quality(domain, threshold=0.1, strict=True)
    return {
        "cells": count,
        "area_m2": float(mesh.owned_cell_measures(domain).sum()),
        "minimum_quality": float(quality.minimum),
        "metric": quality.metric,
    }


def solve(size, h, points):
    import ufl
    from agentfem import fields, mesh, models, studies
    from agentfem.constitutive import elasticity

    original, _ = build(size, h, graded=False)
    uniform = measure(original)
    del original
    start = perf_counter()
    study = studies.static_solid(dimension=2, assumption="plane_stress")
    domain, sizing = build(size, h, graded=True)
    graded = measure(domain)
    model = models.create(study=study, mesh=domain, name="bracket")
    u = model.field(fields.displacement(domain, degree=2))
    mat = elasticity.isotropic_elastic(young=210e9, poisson=0.3, density=7800.0)
    model.material(mat)
    model.fix(u, on=mesh.face(domain, axis="y", value=2.0, tag=1))
    model.traction((0.0, -LOAD), on=mesh.face(domain, axis="x", value=2.0, tag=2))
    result = model.step(target=u).solve_result()
    if result.status != "completed":
        raise RuntimeError(result.status)
    s = elasticity.stress(u.value, mat, study=study)
    vm = ufl.sqrt(s[0, 0] ** 2 - s[0, 0] * s[1, 1] + s[1, 1] ** 2 + 3 * s[0, 1] ** 2)
    recovered = results.project(vm, domain=domain, family="Lagrange", degree=1, name="VM_P1")
    displacement = results.sample_points(u.value, points).reshape(len(points), 2)
    stress = results.sample_points(recovered, points).ravel()
    raw = {
        key: np.asarray(result.quantity(key)).tolist()
        for key in (
            "reaction_force_resultant",
            "external_force_resultant",
            "relative_force_balance_error",
            "strain_energy",
            "external_work",
            "energy_balance_error",
        )
    }
    diagnostics = {
        "graded": graded,
        "uniform": uniform,
        "sizing": sizing,
        "mechanics": raw,
        "graded_seconds_including_mesh": perf_counter() - start,
    }
    return (points, displacement, stress), diagnostics


def run(directory, prior, expected):
    import gmsh
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Run the serial driver in a single process.")
    previous = baseline(prior, expected)
    output = results.SimulationResult("graded-feature-check")
    directory.mkdir(parents=True, exist_ok=False)
    sources = {}
    for filename in (
        "case.py",
        "registered_probes.py",
        "review_probes.py",
        "feature_mesh.py",
        "review_feature_mesh.py",
    ):
        sources[filename] = hashlib.sha256(
            Path(__file__).with_name(filename).read_bytes()
        ).hexdigest()
    details = {}
    attempt = "start"
    try:
        for size in SIZES:
            name = f"bracket_{round(size * 10000)}"
            x, _ = stations("bracket", size)
            rows, levels = [], []
            for h in LEVELS:
                attempt = f"{name} h={h}"
                samples, diagnostics = solve(size, h, x.copy())
                rows.append(samples)
                levels.append(diagnostics)
                # Preserve diagnostics even if a subsequent level fails.
                with (directory / "attempts.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(
                            {"step": attempt, "diagnostics": diagnostics}, allow_nan=False
                        )
                        + "\n"
                    )
                print(attempt, diagnostics["graded"]["cells"], flush=True)
            path = directory / f"{name}.npz"
            np.savez_compressed(
                path,
                x=np.stack([row[0] for row in rows]),
                u=np.stack([row[1] for row in rows]),
                vm=np.stack([row[2] for row in rows]),
            )
            output.add_artifact(name, path)
            output.add_artifact("attempts", directory / "attempts.jsonl")
            details[name] = {
                "levels": levels,
                "report": assess(size, rows, levels),
            }
        output.metadata.update(
            scope="graded versus uniform reference stability, no validation of corner stress",
            gmsh=gmsh.__version__,
            prior_seal=expected,
            uniform=previous,
            sources=sources,
            load_Pa=LOAD,
            grades_m=LEVELS,
            evidence=details,
        )
        count = sum(bool(v["report"]["unresolved"]) for v in details.values())
        output.add_quantity("unresolved_cases", count, unit="1")
        path = output.write_manifest(directory / "result.json")
        receipt = provenance.verify_manifest(path)
        if not receipt.verified:
            raise ValueError(receipt.issues)
        print(json.dumps({"unresolved_cases": count, "seal": receipt.seal_id}))
        return count
    except Exception as exc:
        with (directory / "failure.json").open("x") as stream:
            json.dump(
                {"attempt": attempt, "type": type(exc).__name__, "message": str(exc)}, stream
            )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--seal", required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(int(run(args.output.resolve(), args.prior, args.seal) > 0))
