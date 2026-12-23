# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Re-run 12 fine references with saved weights and no training or Torch import."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import ufl
from agentfem import fields, learning, mesh, results, solvers
from agentfem.provenance import verify_manifest
from audit_transfer import (
    PHYSICS,
    POLICY,
    TEST,
    arrays_for,
    check_models,
    checked,
    replay_neural,
    require,
    review,
)
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc


def independent_problem(physics):
    """Independent UFL formulation; do not import either benchmark producer."""
    domain = mesh.rectangle(
        (0.0, 0.0), (1.0, 1.0), (32, 32), cell_type="triangle", comm=MPI.COMM_SELF
    )
    scalar = physics == "heat"
    field = (fields.temperature if scalar else fields.displacement)(domain)
    u, v = ufl.TrialFunction(field.space), ufl.TestFunction(field.space)
    load = fem.Function(field.space)
    if scalar:
        lhs = 10 * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        zero = PETSc.ScalarType(0.0)
    else:
        young, nu = 1e6, 0.3
        mu = young / (2 * (1 + nu))
        lam = young * nu / ((1 + nu) * (1 - 2 * nu))
        lhs = (
            2 * mu * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v)))
            + lam * ufl.div(u) * ufl.div(v)
        ) * ufl.dx
        zero = np.zeros(2, dtype=PETSc.ScalarType)
    fixed = fem.locate_dofs_geometrical(field.space, lambda x: np.isclose(x[0], 0.0))
    system = solvers.prepare_linear_problem(
        lhs,
        ufl.inner(load, v) * ufl.dx,
        field.value,
        bcs=[fem.dirichletbc(zero, fixed, field.space)],
        options=solvers.LinearSolverOptions(**POLICY),
    )
    return system, load


def relative(x, ref):
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def replay(path, output):
    if output.exists():
        raise FileExistsError(output)
    if MPI.COMM_WORLD.size != 1 or PETSc.ScalarType != np.float64:
        raise ValueError("Use the original serial policy.")
    audited = review(path, Path(__file__).parent)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == audited["sha256"], "Source manifest changed.")
    source = json.loads(raw)
    records = {}
    for width, physics in enumerate(PHYSICS, 1):
        problem = source["metadata"]["problems"][physics]
        original = problem["targets"]["regular"]
        training = problem["training"]
        data = (path.parent / (physics + ".npz")).read_bytes()
        arrays = arrays_for(data, width)
        ids, _ = check_models(training, physics, arrays)
        sig = learning.FieldSignature.from_summary(training["signature"])
        field = sig.outputs[0]
        predictions = replay_neural(TEST, arrays)
        observations = []
        system, load = independent_problem(physics)
        with system:
            nodes = learning.nodal_output(
                system.solution,
                name=field.name,
                unit=field.unit,
                coordinate_unit="m",
                components=field.components,
            )
            require(nodes.encoding.summary() == field.summary(), "Rebuilt source grid differs.")
            for j, s in enumerate(TEST):

                def gaussian(x, s=s, width=width):
                    magnitude = np.exp(-((x[0] - s) ** 2 + (x[1] - 0.5) ** 2) / (2 * 0.16**2))
                    return magnitude if width == 1 else np.stack((0 * magnitude, -magnitude))

                load.interpolate(gaussian)
                system.solve_checked()
                solve = system.summary()["checked_solve"]
                checked(solve)
                delta = relative(predictions[j], nodes.sample())
                measured = original["rounds"][0]["blocks"]["neural"]["cases"][j]["seed_error"]
                # With only one supported boundary, the summed reaction is
                # the negative integral of the applied nodal loading.
                balanced = -np.atleast_1d(results.integral(load, comm=MPI.COMM_SELF))
                reaction = relative(
                    balanced, np.array(original["reference"]["values"][j]["support"])
                )
                # Float32 tanh / GEMM kernels differ. This is a separate replay
                # check in absolute error units, not the solver residual gate.
                require(
                    abs(delta - measured) <= 1e-5 and reaction <= 1e-6, "Seed replay disagrees."
                )
                observations.append(
                    {
                        "s": s,
                        "numpy_error": delta,
                        "recorded_error": measured,
                        "absolute_difference": abs(delta - measured),
                        "reaction_error": reaction,
                        "cold": solve,
                    }
                )
        records[physics] = {"model_id": ids["neural"], "answers": observations}
    result = results.SimulationResult(
        "replay-transfer",
        metadata={
            "source_sha256": audited["sha256"],
            "records": records,
            "reviewer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    output = result.write_manifest(output)
    require(verify_manifest(output).verified, "Output integrity failed.")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.manifest, args.output)
