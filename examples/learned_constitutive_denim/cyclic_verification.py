"""Reversal-path verification using one local, already prepared model bundle."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import constitutive, extensions, materials, provenance
from case import specification
from cyclic_patch import protocol as p

from agentfem_learning.learned_constitutive import run_small_strain_material_history


def bind(root):
    spec = specification(root.resolve())
    if spec.artifact_sha256.removeprefix("sha256:") != p.MANIFEST:
        raise ValueError("This protocol requires the pinned, migrated expanded model.")
    extensions.load_extension("agentfem-learning.learned-constitutive")
    learned = materials.learned(spec)
    runtime = learned.runtime_evidence()
    if (runtime["weights_sha256"], runtime["device"], runtime["dtype"]) != (
        p.WEIGHTS,
        "cpu",
        "float64",
    ):
        raise ValueError("Unexpected runtime or model weights.")
    return learned


def mixed(strain):
    tensor = np.zeros((len(strain), 3, 3))
    tensor[:, 0, 0] = strain
    control = np.zeros((3, 3), dtype=bool)
    control[0, 0] = True
    return constitutive.MaterialLoadingPath(
        np.arange(len(strain), dtype=float),
        tensor,
        stress=np.zeros_like(tensor),
        strain_control=control,
        coordinate_name="station",
    )


def history(law, material, strain):
    path = mixed(strain)
    if law == "j2":
        response = constitutive.PlasticMaterialHistoryStep(material, path).solve()
        peeq, valid = response.equivalent_plastic_strain, True
    else:
        response = run_small_strain_material_history(material, path, control_tolerance=1.0e-9)
        peeq = response.state_variable("peeq")
        valid = response.completed and set(response.applicability) == {"in_domain"}
    free = response.stress[:, ~path.strain_control]
    return {
        "strain": strain.tolist(),
        "in_domain": valid,
        "stress_pa": response.stress[:, 0, 0].tolist(),
        "maximum_free_stress_pa": np.max(np.abs(free), axis=1).tolist(),
        "peeq": peeq.tolist(),
    }, response


def local_checks(material, response):
    errors = []
    for i in (1, 4, 8):
        point = constitutive.SmallStrainMaterialPointInput(
            strain_old=response.path.strain[i - 1],
            strain_new=response.path.strain[i],
            time=float(i),
            time_increment=1.0,
            parameters=material.parameters,
            state_old=response.state[i - 1],
            state_schema=material.state_schema,
            parameter_schema=material.parameter_schema,
        )
        check = constitutive.check_small_strain_material_tangent(
            material, point, relative_step=1e-8, tolerance=2e-5
        )
        errors.append(check.relative_error)
    rejected = run_small_strain_material_history(
        material,
        mixed(np.r_[p.stations()[:5], 0.04]),
        control_tolerance=1.0e-9,
        failure_policy="return_partial",
    )
    if rejected.completed or rejected.failure["step_index"] != 5:
        raise ValueError("Expected a refusal after four accepted stations.")
    np.testing.assert_array_equal(rejected.state, response.state[:5])
    np.testing.assert_array_equal(rejected.stress, response.stress[:5])
    return errors, rejected.failure["code"]


def setup(material):
    from agentfem import amplitudes, fields, mesh, models, solvers, steps, studies
    from dolfinx import mesh as dxmesh
    from mpi4py import MPI

    domain = dxmesh.create_unit_cube(MPI.COMM_WORLD, 2, 1, 1)
    model = models.create(study=studies.static_solid(dimension=3, nonlinear=True), mesh=domain)
    u = model.field(fields.displacement(domain))
    law = model.material(material)
    for i, axis in enumerate("xyz"):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0.0), component=i)
    left = mesh.face(domain, axis="x", value=0.0)
    right = mesh.face(domain, axis="x", value=1.0)
    model.fix(u, on=right, component=0, value=0.0032)
    step = model.step(
        target=u,
        material=law,
        incrementation=steps.fixed(12),
        amplitude=amplitudes.tabular(np.arange(13) / 12, p.stations() / 0.0032),
        solver_options=solvers.newton(relative_tolerance=1e-10, absolute_tolerance=1.0e-5),
        progress=False,
    )
    return step, (right, left)


def run_structure(material, checkpoint):
    from agentfem.results import reaction_resultant
    from mpi4py import MPI

    def run(step, faces, first):
        rows = []
        saved = None
        for i in range(first, 13):
            step.solve(until=i / 12)
            if len(step.accepted_increments) != i or step.accepted_load_factor != i / 12:
                raise RuntimeError("Changed station spacing.")
            rows.append([reaction_resultant(step, on=side, component=0) for side in faces])
            if i == 4:
                saved = step.save_checkpoint(checkpoint, portable=True)
        return np.asarray(rows), saved

    live, faces = setup(material)
    force, saved = run(live, faces, 1)
    repeated, boundaries = setup(material)
    repeated.load_checkpoint(saved)
    replay, _ = run(repeated, boundaries, 5)
    if not (live.last_solve_info.completed_step and repeated.last_solve_info.completed_step):
        raise RuntimeError("Incomplete step.")

    def state(step):
        return {**step.state.snapshot(), "displacement": step.solution.x.array.copy()}

    before, after = state(live), state(repeated)
    if set(before) != set(after):
        raise RuntimeError("Restart changed the state schema.")
    changes = {}
    for name, value in before.items():
        if value.shape != after[name].shape:
            raise RuntimeError("Restart changed the local layout.")
        scaled = np.abs(value - after[name]) / (1e-12 + 1e-10 * np.abs(value))
        changes[name] = float(MPI.COMM_WORLD.allreduce(np.max(scaled, initial=0.0), op=MPI.MAX))
    return (
        {
            "right_n": force[:, 0].tolist(),
            "left_n": force[:, 1].tolist(),
            "resumed_n": replay[:, 0].tolist(),
            "state_scaled_max": changes,
        },
        live.solve_result(),
        saved,
    )


def run_patch(laws, output):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    output = output.resolve()
    state_files = {}
    trace = {
        "policy": p.POLICY,
        "parameters": p.PARAMETERS,
        "hardening_pa": p.HARDENING,
        "points": {},
        "structure": {},
    }
    for name, material in laws.items():
        trace["points"][name], response = history(name, material, p.stations())
        if name == "learned":
            trace["tangent_relative_error"], trace["ood"] = local_checks(material, response)
        trace["structure"][name], result, saved = run_structure(material, output / name)
        # A checkpoint JSON alone cannot restore the nodal or quadrature state.
        checkpoint = json.loads(saved.read_bytes())
        if name == "j2":
            state_files["reference_checkpoint"] = saved
        for key in ("nodal_state", "quadrature_state"):
            member = Path(checkpoint[key]["path"])
            if member.name != str(member):
                raise ValueError("Expected a checkpoint-local file.")
            state_files[f"{name}_{key}"] = saved.parent / member
        if name == "learned":
            learned_result = result
    report = p.checks(trace)
    learned_result.metadata["cyclic_patch"] = trace
    for name, member in state_files.items():
        learned_result.add_artifact(name, member)
    learned_result.add_verification(report)
    path = learned_result.write_manifest(output / "result.json", comm=comm)
    seal = provenance.verify_manifest(path)
    if not seal.verified:
        raise ValueError(f"Incomplete patch evidence: {seal.issues}")
    if comm.rank == 0:
        print(
            json.dumps(
                {
                    "path": str(path),
                    "seal": seal.seal_id,
                    "accepted": report.acceptable,
                    "ranks": comm.size,
                }
            ),
            flush=True,
        )
    report.require()


def run_cycles(laws, output):
    from agentfem import results
    from cyclic_patch.protocol import cycle_comparisons

    from agentfem_learning.learned_constitutive import uniaxial_cycle_metrics

    result = results.SimulationResult("cyclic_history_comparison")
    paths = {}
    for density in (3, 6):
        strain = p.cyclic(density)
        for law, material in laws.items():
            name = f"{law}_{density}"
            row, _ = history(law, material, strain)
            stress = p.check_path(row, strain)
            row["cycles"] = uniaxial_cycle_metrics(
                strain, stress, boundaries=range(0, len(strain), 4 * density)
            )
            paths[name] = row
            print(json.dumps({"name": name, "end_peeq": row["peeq"][-1]}), flush=True)
    result.metadata["laws"] = {
        "j2": laws["j2"].as_dict(),
        "learned": laws["learned"].evidence(runtime=laws["learned"].runtime_evidence()),
    }
    result.metadata["paths"] = paths
    result.metadata["comparison"] = cycle_comparisons(paths)
    path = result.write_manifest(output / "cycles.json")
    print(json.dumps({"path": str(path), "seal": provenance.verify_manifest(path).seal_id}))


def main():
    from mpi4py import MPI

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cycles", action="store_true")
    args = parser.parse_args()
    laws = {
        "j2": constitutive.J2LinearIsotropicHardening(
            **p.PARAMETERS, hardening_modulus=p.HARDENING
        ),
        "learned": bind(args.bundle),
    }
    if args.cycles:
        if MPI.COMM_WORLD.size != 1:
            raise ValueError("The long history comparison is serial.")
        run_cycles(laws, args.output)
    else:
        run_patch(laws, args.output)


if __name__ == "__main__":
    main()
