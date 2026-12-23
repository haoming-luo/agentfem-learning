# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""When are two fields called 'von Mises / Pa at probes' really different?"""

import json

import numpy as np
from agentfem import learning

YOUNG = 210e9
NU = 0.3
K = 1.0e-3
Y = np.linspace(0.0, 1.0, 101)
POINTS = np.column_stack((np.full_like(Y, 0.37), Y))
REFERENCE = np.abs(YOUNG * K * (Y - 0.5))
SCALAR_FIRST = ("von_mises", "L2_P1", "sample")
TENSOR_FIRST = ("L2_P1", "sample", "von_mises")


def observable(order):
    """Describe the observation, not a particular mesh resolution or run."""
    return learning.FieldEncoding(
        name="vm",
        role="output",
        unit="Pa",
        representation="point_samples",
        mesh_policy="registered_mesh_family",
        shape=(1, len(Y)),
        metadata={"kinematics": "plane_stress", "processing": order},
    )


def compare(n):
    """Interpolate exact kinematics. No constitutive fit or equilibrium solve."""
    import ufl
    from agentfem import fields, mesh, models, results, studies
    from agentfem.constitutive import elasticity
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Run the manufactured control in serial.")
    domain = mesh.rectangle((0.0, 0.0), (1.0, 1.0), (n, n), cell_type="triangle")
    study = studies.static_solid(dimension=2, assumption="plane_stress")
    model = models.create(study=study, mesh=domain, name="pure_bending")
    u = model.field(fields.displacement(domain, degree=2))
    u.value.interpolate(
        lambda x: np.vstack(
            (-K * x[0] * (x[1] - 0.5), K / 2 * (x[0] ** 2 + NU * (x[1] - 0.5) ** 2))
        )
    )
    mat = elasticity.isotropic_elastic(young=YOUNG, poisson=NU, density=7800.0)
    stress = elasticity.stress(u.value, mat, study=study)

    def sample(expr):
        p = results.project(expr, domain=domain, family="Lagrange", degree=1)
        return results.sample_points(p, POINTS)

    def square(s):
        a, b, c = s[0, 0], s[1, 1], s[0, 1]
        return a**2 - a * b + b**2 + 3 * c**2

    scalar = sample(ufl.sqrt(square(stress))).ravel()
    tensor = sample(stress).reshape(len(Y), 2, 2).transpose(1, 2, 0)
    return scalar, np.sqrt(square(tensor))


def require_scoring():
    score = getattr(learning, "sampled_field_errors", None)
    if callable(score):
        return score
    raise RuntimeError("Install the paired AgentFEM core with learning.sampled_field_errors.")


def errors(values):
    score = require_scoring()
    scores = score(REFERENCE[None], values[None])["all"]
    return {
        "relative_l2": scores["global_l2"],
        "max_over_peak": scores["worst_linf"],
        "neutral_difference_Pa": float(values[len(Y) // 2]),
        "minimum_Pa": float(np.min(values)),
    }


if __name__ == "__main__":
    require_scoring()
    report = {}
    for n in (5, 11, 23, 10):
        scalar, tensor = compare(n)
        report[n] = {"scalar_first": errors(scalar), "tensor_first": errors(tensor)}
    print(json.dumps(report, indent=2, allow_nan=False))
    if any(x["tensor_first"]["max_over_peak"] > 1e-8 for x in report.values()):
        raise SystemExit("Component projection did not reproduce the affine tensor.")
    if max(report[n]["scalar_first"]["max_over_peak"] for n in (5, 11, 23)) <= 1e-4:
        raise SystemExit("No measurable order sensitivity on the odd meshes.")
