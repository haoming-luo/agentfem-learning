"""Physical contract and stand-alone reference project; no surrogate or weights."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from agentfem import learning


def problem():
    return learning.FieldSignature(
        layout="rod-length-1m:65-increasing-x:flux-100:linear-k-v1",
        inputs=(learning.FieldEncoding("a", "input", "1", shape=()),),
        outputs=(
            learning.FieldEncoding(
                "rise", "output", "K", shape=(65,), representation="point_samples"
            ),
        ),
    )


@dataclass(frozen=True)
class Graded:
    conductivity: object


def solve(q):
    """2D insulated strip; x-only conduction. Extract 65 centreline probes."""
    import ufl
    from agentfem import fields, mesh, models, results, studies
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
    result = model.step(target=rise).solve_result()
    if result.status != "completed":
        raise RuntimeError("Heat solve did not complete.")
    probes = np.column_stack([np.linspace(0, 1, 65), np.full(65, 0.0625)])
    values = results.sample_points(rise.value, probes).reshape(1, 65)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite temperature.")
    return result, values


def rod_fem(q):
    return {"rise": solve(q)[1]}


def main():
    from agentfem import project, verification

    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=float, required=True)
    a = parser.parse_args().a
    if not 0 < a <= 1:
        raise ValueError("Expected a positive conductivity gradient up to 1.")
    q = {"a": np.array([a])}
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    result, values = solve(q)
    x = np.linspace(0, 1, 65)
    result.add_history("rise_K", x, values[0], abscissa_name="x", abscissa_unit="m", unit="K")
    result.metadata.update(field_request_id=problem().request_id(q), rise_K=values[0].tolist())
    claim = verification.VerificationClaim.compare(
        name="rod_probe_check",
        observable="rise_K",
        actual=values[0],
        expected=10 * np.log1p(a * x) / a,
        absolute_tolerance=1e-7,
        relative_tolerance=1e-4,
        reference="integrated steady conduction equation",
        validity_domain="unit rod, insulated sides, linear conductivity",
    )
    prior = result.verification
    if prior is not None and not prior.acceptable:
        raise ValueError("Rejected solver result.")
    claims = () if prior is None else prior.claims
    result.add_verification(verification.report(*claims, claim, scope="rod probes"))
    run.publish(result)


if __name__ == "__main__":
    main()
