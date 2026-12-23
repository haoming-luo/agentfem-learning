# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Route five rod requests. Give the reviewer the result, not the release database."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from agentfem import learning, provenance, results
from run import check, inputs, problem, review


@dataclass(frozen=True)
class Graded:
    conductivity: object


def rod_fem(q):
    """2D insulated strip; x-only conduction. Extract 65 centreline probes."""
    import ufl
    from agentfem import fields, mesh, models, studies
    from mpi4py import MPI

    a = float(q["a"][0])
    domain = mesh.rectangle(
        (0.0, 0.0), (1.0, 0.125), (128, 16), cell_type="quadrilateral", comm=MPI.COMM_SELF
    )
    model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
    rise = model.field(fields.temperature(domain, value=0.0, degree=1))
    x = ufl.SpatialCoordinate(domain)[0]
    model.material(Graded(conductivity=10 * (1 + a * x)))
    model.prescribed_temperature(rise, 0.0, on=mesh.face(domain, axis="x", value=0.0))
    model.heat_flux(100.0, on=mesh.face(domain, axis="x", value=1.0))
    model.step(target=rise).solve_result()
    probes = np.column_stack([np.linspace(0, 1, 65), np.full(65, 0.0625)])
    return {"rise": results.sample_points(rise.value, probes).reshape(1, 65)}


def integrate(q):
    """Eight-point Gauss integration on each interval; no training formula."""
    nodes, weights = np.polynomial.legendre.leggauss(8)
    x = (np.arange(64)[:, None] + 0.5 * (1 + nodes)) / 64
    field = np.r_[0.0, np.cumsum(10 / (1 + q["a"][0] * x) @ weights / 128)]
    return {"rise": field[None, :]}


def compare(q, output):
    target = integrate(q)["rise"][0]
    y = output["rise"][0]
    return {
        "relative_l2": float(np.linalg.norm(y - target) / np.linalg.norm(target)),
        "peak_relative": float(abs(y.max() - target.max()) / target.max()),
    }


def export(result, directory):
    import pyvista as pv

    # Display the probes themselves. Never interpolate a missing answer.
    points = np.zeros((65, 3))
    points[:, 0] = np.linspace(0, 1, 65)
    grid = pv.lines_from_points(points).cast_to_unstructured_grid()
    for key, item in result.histories.items():
        grid.point_data[key] = np.asarray(item.values)
    path = directory / "probes.vtu"
    grid.save(path)
    result.add_artifact("probes", path)
    result.metadata["visualization"] = {"primary_artifact": "probes"}


def run(directory, *, fem=False, view=False):
    if not hasattr(learning, "field_run_summary"):
        raise RuntimeError("feature_missing: field runs require the paired development core")
    if fem:
        import agentfem
        import dolfinx
        from mpi4py import MPI

        if MPI.COMM_WORLD.size != 1:
            raise ValueError("One serial process owns this reference-call budget.")
        ref = rod_fem
        revision = f"rod:quad-q1:128x16:v1:agentfem-{agentfem.__version__}:dolfinx-{dolfinx.__version__}"
    else:
        revision, ref = "rod:gauss8:v1", integrate

    directory.mkdir(parents=True, exist_ok=False)
    spec = problem()
    model, recipe, report = review(spec, 2)
    reference = spec.bind(ref, signature=spec, revision=revision)
    channel = learning.ModelReleases.create(
        directory / "project.sqlite", project="rod", policy_id="rod:02-42:monotone:one-call:v1"
    ).activate_fields(report, expected_evaluation=report["evaluation_id"])

    ids = ["1173", "2063", "4073", "4713", "5713"]
    if any(set(ids).intersection(part) for part in report["partitions"].values()):
        raise ValueError("A planned request overlaps model development or confirmation.")
    cases = [inputs([item]) for item in ids]
    expected = [spec.request_id(q) for q in cases]
    budget = learning.SolveBudget(1)
    answers = [
        channel.route(
            q,
            model=model,
            domain=lambda x: 0.02 <= x["a"][0] <= 0.42,
            check=check,
            budget=budget,
            reference=reference,
            reference_check=check,
        )
        for q in cases
    ]
    result = results.SimulationResult("rod-cohort")
    checks, records = {}, {}
    for i, (q, row) in enumerate(zip(cases, answers, strict=True)):
        label = f"{row.status}_{ids[i]}_K"
        entry = {"a": float(q["a"][0]), "answer": None}
        records[row.request_id] = entry
        if row.prediction is None:
            continue
        y = row.prediction.outputs
        result.add_history(
            label,
            np.linspace(0, 1, 65),
            y["rise"][0],
            abscissa_name="x",
            abscissa_unit="m",
            unit="K",
        )
        entry["answer"] = label
        if row.status == "direct" and i in (0, 2):
            entry["vs_gauss"] = compare(q, y)
            checks[row.request_id] = max(entry["vs_gauss"].values()) <= 0.002
        if fem and row.status == "reference":
            entry["vs_gauss"] = compare(q, y)

    result.metadata.update(rod_cases=records, recipe=recipe, reference_revision=revision)
    pin = channel.record_fields(
        result,
        answers,
        expected_requests=expected,
        evaluation=report,
        budget=budget,
        direct_checks=checks,
    )
    if view and result.histories:
        export(result, directory)
    path = result.write_manifest(directory / "result.json", include_histories=True)
    receipt = provenance.verify_manifest(path)
    if not receipt.verified:
        raise RuntimeError(receipt.issues)
    return {"run": pin, "seal": receipt.seal_id}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fem", action="store_true", help="Use a real AgentFEM Q1 reference")
    parser.add_argument(
        "--view", action="store_true", help="Save a VTU probe line with PyVista"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.directory.resolve(), fem=args.fem, view=args.view)))
