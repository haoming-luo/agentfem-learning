"""A parametric plane-stress coupon. The field contract does not import FEM."""

from pathlib import Path

import numpy as np
from agentfem import campaigns, datasets, learning

from agentfem_learning.neural_operators import NeuralOperatorCampaignAdapter

SPACE = campaigns.ParameterSpace.create(
    campaigns.RealParameter("left", 0.15, 0.35, unit="m"),
    campaigns.RealParameter("right", 0.15, 0.35, unit="m"),
    campaigns.RealParameter("spacing", 1.0, 1.6, unit="m"),
    campaigns.ChoiceParameter("aspect", (1.0, 0.72)),
)


def holes(parameters):
    p = SPACE.validate(parameters)
    length = p["spacing"] / 2
    return ((1.5 - length, p["left"]), (1.5 + length, p["right"]))


def probes(parameters):
    """Follow material rays, not grid indices or filled-in voids."""
    angle = np.arange(24) * np.pi / 12
    cos, sin = np.cos(angle), np.sin(angle)
    resolution = np.hypot(cos, sin / parameters["aspect"])
    points = []
    for x, a in holes(parameters):
        radius = np.linspace(a / resolution + 0.018, np.full(24, 0.46), 4)
        points.append(np.stack((x + radius * cos, 0.5 + radius * sin), axis=-1))
    return np.asarray(points).reshape(192, 2)


def solve(parameters, h):
    import gmsh
    import ufl
    from agentfem import fields, mesh, models, results, studies
    from agentfem.constitutive import elasticity
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1 or gmsh.isInitialized():
        raise RuntimeError("Use one independent process with no active CAD session.")
    points = probes(parameters)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("two_voids")
        cad = gmsh.model.occ
        plate = cad.addRectangle(0, 0, 0, 3, 1)
        cuts = [
            (2, cad.addDisk(x, 0.5, 0, a, a * parameters["aspect"]))
            for x, a in holes(parameters)
        ]
        surfaces, _ = cad.cut([(2, plate)], cuts)
        cad.synchronize()
        gmsh.model.addPhysicalGroup(2, [tag for dim, tag in surfaces])
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h / 2)
        gmsh.model.mesh.generate(2)
        domain = mesh.import_gmsh_model(gmsh.model, MPI.COMM_SELF, gdim=2).domain
    finally:
        gmsh.finalize()
    study = studies.static_solid(dimension=2, assumption="plane_stress")
    model = models.create(study=study, mesh=domain, name="coupon")
    u = model.field(fields.displacement(domain, degree=2))
    material = elasticity.isotropic_elastic(young=210e9, poisson=0.3, density=7800)
    model.material(material)
    model.fix(u, on=mesh.face(domain, axis="x", value=0, tag=1))
    model.traction((1e6, 0.0), on=mesh.face(domain, axis="x", value=3.0, tag=2))
    result = model.step(target=u).solve_result()
    if result.status != "completed":
        raise RuntimeError(result.status)
    stress = elasticity.stress(u.value, material, study=study)
    xx, yy, xy = stress[0, 0], stress[1, 1], stress[0, 1]
    vm = ufl.sqrt(xx**2 - xx * yy + yy**2 + 3 * xy**2)
    recovered = results.project(vm, domain=domain, family="Lagrange", degree=1, name="VM_P1")
    return {
        "u": results.sample_points(u.value, points).reshape(192, 2).T,
        "vm": results.sample_points(recovered, points).reshape(1, 192),
    }


def field(name, role, unit, channels=1):
    return learning.FieldEncoding(
        name=name,
        role=role,
        unit=unit,
        shape=(channels, 192),
        representation="point_samples",
        mesh_policy="registered_mesh_family",
    )


def extract(case, outcome):
    return datasets.FieldCaseData(
        fields={"nominal": np.full((1, 192), 1e6), **outcome.outputs},
        coordinates={"xy": probes(case.parameters)},
    )


def adapter():
    return NeuralOperatorCampaignAdapter(
        specification=learning.NeuralOperatorSpec(
            architecture="kernel_regression",
            inputs=(field("nominal", "input", "Pa"),),
            outputs=(field("vm", "output", "Pa"), field("u", "output", "m", 2)),
            parameter_inputs=SPACE.names,
            boundary_encoding="left clamped; right uniform +x 1 MPa",
        ),
        coordinate_names=("xy",),
        metadata={
            "family": "two_voids",
            "coordinate_system": "cartesian",
            "coordinate_unit": "m",
        },
        extract=extract,
    )


def campaign(h):
    if not 0.005 <= h <= 0.12:
        raise ValueError("Mesh size outside the coupon envelope.")

    def evaluate(parameters):
        return solve(parameters, h)

    return campaigns.create(
        name="two_voids",
        parameter_space=SPACE,
        outputs=tuple(
            datasets.Quantity(
                o.name,
                shape=o.shape,
                unit=o.unit,
                kind="sampled_field",
                field_encoding=o.summary(),
            )
            for o in adapter().specification.outputs
        ),
        evaluate=evaluate,
        scientific_inputs={
            "problem": Path(__file__).resolve(),
            "mesh_h_m": h,
            "P2": "plane stress",
            "traction_Pa": 1e6,
            "stress": "P1 projected VM",
            "young_Pa": 210e9,
            "poisson": 0.3,
        },
    )
