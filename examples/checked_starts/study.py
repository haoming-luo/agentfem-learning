# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Checked linear starts on unseen load positions, not unseen meshes."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter as clock

import numpy as np
from agentfem import constitutive, fields, mesh, models, operators, solvers, studies
from agentfem.constitutive import elasticity
from agentfem.provenance import verify_manifest
from agentfem.results import SimulationResult
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc

from agentfem_learning.reduced import PODInterpolator

TRAIN = np.linspace(0.2, 0.8, 11)
QUERY = [0.223, 0.289, 0.361, 0.428, 0.497, 0.582, 0.662, 0.774]
ARMS = ["zero", "previous", "coarse", "linear", "gaussian"]
OPTIONS = solvers.LinearSolverOptions(
    ksp_type="cg", pc_type="jacobi", rtol=1e-9, atol=1e-12, max_it=2000
)


class Case:
    """Keep the operator fixed. Only the nodal right hand side varies."""

    def __init__(self, physics, n, stack, *, domain=None):
        if physics not in {"heat", "elasticity"}:
            raise ValueError("Select heat or elasticity.")
        if domain is None:
            domain = mesh.rectangle(
                (0.0, 0.0), (1.0, 1.0), (n, n), cell_type="triangle", comm=MPI.COMM_SELF
            )
        elif n is not None:
            raise ValueError("Provide either a grid size or a domain, not both.")
        left = mesh.boundary(domain, lambda x: np.isclose(x[0], 0), name="left", tag=1)
        self.scalar = physics == "heat"
        if self.scalar:
            m = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
            field = m.field(fields.temperature(domain))
            m.material(
                constitutive.thermoelastic(
                    name="solid",
                    young=1e6,
                    poisson=0.3,
                    density=1.0,
                    thermal_expansion=1e-5,
                    conductivity=10.0,
                    specific_heat=500.0,
                    reference_temperature=300.0,
                )
            )
            m.prescribed_temperature(field, 0.0, on=left)
        else:
            study = studies.static_solid(dimension=2, assumption="plane_strain")
            m = models.create(study=study, mesh=domain)
            field = m.field(fields.displacement(domain))
            m.material(elasticity.isotropic_elastic(young=1e6, poisson=0.3, density=1.0))
            m.clamp(field, on=left)
        self.u = field.value
        self.space = self.u.function_space
        self.load = fem.Function(self.space)
        self.xy = self.space.tabulate_dof_coordinates()[:, :2]
        self.layout = sha256(self.xy.tobytes()).hexdigest()
        force = operators.heat_source_vector if self.scalar else operators.body_force_vector
        self.problem = m.step(
            target=field, F=force(self.load, field), solver_options=OPTIONS
        ).problem
        self.prepared = stack.enter_context(self.problem.prepare())

    def update(self, s):
        x, y = self.xy.T
        f = np.exp(-0.5 * ((x - s) ** 2 + (y - 0.5) ** 2) / 0.16**2)
        self.load.x.array[:] = f if self.scalar else np.stack((0 * x, -f), axis=1).ravel()

    def solve(self, guess=None, source=None):
        self.prepared.solve_checked(
            initial_guess=guess, source=source, retry_from_zero=guess is not None
        )
        return self.prepared.summary()["checked_solve"]

    def resultant(self):
        reactions = self.problem.reaction_field().x.array.reshape(len(self.xy), -1)
        return reactions[np.isclose(self.xy[:, 0], 0.0)].sum(axis=0)


def snapshots(physics, n):
    start = clock()
    with ExitStack() as stack:
        case = Case(physics, n, stack)
        snapshots, reports = [], []
        for s in TRAIN:
            case.update(s)
            reports.append(case.solve())
            snapshots.append(case.u.x.array.copy())
    training = {
        "snapshot_seconds": clock() - start,
        "solves": reports,
        "coordinate_order_sha256": case.layout,
    }
    models_by_name = {}
    for name, scale in (("linear", None), ("gaussian", 0.075)):
        start = clock()
        pod = PODInterpolator.fit(TRAIN, snapshots, rank=8, length_scale=scale)
        training[name] = {**pod.summary(), "fit_seconds": clock() - start}
        models_by_name[name] = pod
    return case.layout, models_by_name, training


def references(physics, n):
    with ExitStack() as stack:
        case = Case(physics, n, stack)
        refs = []
        for s in QUERY:
            case.update(s)
            case.solve()
            refs.append((case.u.x.array.copy(), case.resultant()))
        return refs


def relative(x, ref):
    scale = np.linalg.norm(ref)
    if not np.isfinite(scale) or not scale > 0.0 or x.shape != ref.shape:
        raise ArithmeticError("Invalid reference or layout.")
    error = float(np.linalg.norm(x - ref) / scale)
    if not np.isfinite(error):
        raise ArithmeticError("Non-finite discrepancy.")
    return error


def measure(physics, n, layout, arm, predictors, refs):
    records = []
    start = clock()
    with ExitStack() as stack:
        case = Case(physics, n, stack)
        if case.layout != layout:
            raise ValueError("DOF order changed; cannot transfer fixed-grid snapshots.")
        if arm in predictors or arm == "coarse":
            seed = fem.Function(case.space)
        if arm == "coarse":
            low = Case(physics, n // 4, stack)
            cells = np.arange(case.space.mesh.topology.index_map(2).size_local, dtype=np.int32)
            data = fem.create_interpolation_data(case.space, low.space, cells)
            if np.any(data.src_owner < 0):
                raise ValueError("A target point lies outside the source mesh.")
        setup = clock() - start
        for i, s in enumerate(QUERY):
            t0 = clock()
            case.update(s)
            t1 = clock()
            guess = coarse_report = source = None
            if arm in predictors:
                seed.x.array[:] = predictors[arm]([s])[0]
                guess = seed
                source = predictors[arm].summary()["revision"]
            elif arm == "previous" and i:
                guess, source = case.u, f"previous:{QUERY[i - 1]}"
            elif arm == "coarse":
                low.update(s)
                coarse_report = low.solve()
                seed.interpolate_nonmatching(low.u, cells, data)
                guess, source = seed, f"P1:{n // 4}"
            t2 = clock()
            report = case.solve(guess, source)
            t3 = clock()
            field, resultant = refs[i]
            field_error = relative(case.u.x.array, field)
            reaction_error = relative(case.resultant(), resultant)
            if max(field_error, reaction_error) > 1e-6:
                raise ArithmeticError((arm, s, field_error, reaction_error))
            records.append(
                {
                    "s": s,
                    "rhs_seconds": t1 - t0,
                    "seed_seconds": t2 - t1,
                    "solve_seconds": t3 - t2,
                    "coarse_report": coarse_report,
                    "field_error": field_error,
                    "reaction_error": reaction_error,
                    "report": report,
                }
            )
        t4 = clock()
    cleanup = clock() - t4
    online = (
        setup
        + cleanup
        + sum(r[k] for r in records for k in ("rhs_seconds", "seed_seconds", "solve_seconds"))
    )
    return {
        "online_seconds": online,
        "setup_seconds": setup,
        "cleanup_seconds": cleanup,
        "cases": records,
    }


def compare(physics, n=56):
    layout, predictors, training = snapshots(physics, n)
    refs = references(physics, n)
    rounds = [
        {
            name: measure(physics, n, layout, name, predictors, refs)
            for name in ARMS[i:] + ARMS[:i]
        }
        for i in range(len(ARMS))
    ]
    times = {name: median(r[name]["online_seconds"] for r in rounds) for name in ARMS}
    summary = {}
    for name in ARMS:
        rows = [row for r in rounds for row in r[name]["cases"]]
        starts = [row["report"] for row in rows]
        low = [row["coarse_report"] for row in rows if row["coarse_report"] is not None]
        summary[name] = {
            "median_seconds": times[name],
            "median_ratio_vs_zero": times["zero"] / times[name],
            "fine_iterations": sum(s["total_iterations"] for s in starts),
            "coarse_iterations": sum(s["total_iterations"] for s in low),
            "retries": sum(len(s["attempts"]) - 1 for s in starts + low),
            "worst_field": max(row["field_error"] for row in rows),
            "worst_reaction": max(row["reaction_error"] for row in rows),
            "worst_residual_ratio": max(
                s["attempts"][-1]["final_residual"] / s["threshold"] for s in starts + low
            ),
        }
        print(physics, name, summary[name], flush=True)
    return {"n": n, "training": training, "summary": summary, "rounds": rounds}


def main(output):
    if MPI.COMM_WORLD.size != 1 or PETSc.ScalarType != np.float64:
        raise RuntimeError("Use one rank, double precision real PETSc.")
    if output.exists():
        raise FileExistsError(output)
    runs = {kind: compare(kind) for kind in ("heat", "elasticity")}
    faster = {
        arm: all(
            r[arm]["online_seconds"] < r[base]["online_seconds"]
            for run in runs.values()
            for r in run["rounds"]
            for base in ARMS[:3]
        )
        for arm in ARMS[3:]
    }
    metadata = {
        "train": TRAIN.tolist(),
        "test": QUERY,
        "options": OPTIONS.summary(),
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {k: version(k) for k in ("agentfem", "agentfem-learning", "numpy")},
        "petsc": PETSc.Sys.getVersion(),
        "runs": runs,
        "consistently_faster": faster,
    }
    manifest = SimulationResult("checked-starts", metadata=metadata).write_manifest(output)
    if not verify_manifest(manifest).verified:
        raise RuntimeError("Evidence seal failed.")
    print(manifest, faster)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
