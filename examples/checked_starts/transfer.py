# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Preloaded initial guesses for two stationary PDEs on three target grids."""

import argparse
import os
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch
from agentfem import campaigns, datasets, fields, learning, mesh, results
from agentfem.provenance import content_fingerprint, scientific_input_manifest, verify_manifest
from dolfinx import mesh as dxmesh
from mpi4py import MPI
from petsc4py import PETSc
from study import OPTIONS, Case, relative

from agentfem_learning.reduced import PODInterpolator

TRAIN = np.linspace(0.2, 0.8, 17)
TEST = [0.218, 0.322, 0.404, 0.549, 0.681, 0.789]
ARMS = ["zero", "previous", "coarse", "linear", "neural"]
TARGETS = ["regular", "remesh", "hole"]
NN = learning.TorchMLPSurrogate(
    hidden_layers=(32, 32),
    epochs=1500,
    batch_size=17,
    learning_rate=0.005,
    seed=20261223,
)
THREADS = (
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
)


def grid(target, *, coarse=False):
    if target not in TARGETS:
        raise ValueError("Unknown geometry.")
    n = 16 if coarse else (32 if target == "regular" else 48)
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 1.0),
        (n, n),
        cell_type="triangle",
        comm=MPI.COMM_SELF,
    )
    if target == "hole":
        cells = np.arange(domain.topology.index_map(2).size_local, dtype=np.int32)
        centers = dxmesh.compute_midpoints(domain, 2, cells)[:, :2]
        outside = np.max(np.abs(centers - 0.5), axis=1) > 0.125
        domain = dxmesh.create_submesh(domain, 2, cells[outside])[0]
    if not coarse and target != "regular":
        xy = domain.geometry.x[:, :2]
        dist = np.max(np.abs(xy - 0.5), axis=1)
        movable = ~np.isclose(dist, 0.5)
        if target == "hole":
            movable &= ~np.isclose(dist, 0.125)
        xy[movable] += np.random.default_rng(48).uniform(
            -0.12 / n, 0.12 / n, (movable.sum(), 2)
        )
    return domain


def describe(field, physics):
    if physics == "heat":
        return learning.nodal_output(field, name="rise", unit="K", coordinate_unit="m")
    return learning.nodal_output(
        field, name="displacement", unit="m", coordinate_unit="m", components=("x", "y")
    )


def signature(nodes, physics):
    return learning.FieldSignature(
        inputs=(learning.FieldEncoding("s", "input", "m", shape=()),),
        outputs=(nodes.encoding,),
        layout=f"intact-{physics}:gaussian-load:v1",
    )


def fingerprint(data, label):
    identity = scientific_input_manifest(data, label=label)
    if not identity["complete"]:
        raise RuntimeError("Unidentified scientific input.")
    return identity["fingerprint"]


def fit_network(pod, snapshots):
    # Coefficients and normalization come exclusively from the training partition.
    pairs = zip(TRAIN, pod.space.encode(snapshots), strict=True)
    samples = tuple(
        datasets.Sample(f"train-{i}", {"s": float(s)}, {"modes": modes})
        for i, (s, modes) in enumerate(pairs)
    )
    data = datasets.ScientificDataset(
        parameter_space=campaigns.ParameterSpace.create(
            campaigns.RealParameter("s", 0.2, 0.8, unit="m")
        ),
        quantities=(datasets.Quantity("modes", shape=(8,), kind="pod_coefficients"),),
        samples=samples,
        metadata={"basis_id": pod.space.fingerprint},
    )
    with torch.random.fork_rng(devices=[]):
        fit = NN.fit(data)
    if not np.isfinite(fit.loss_history).all():
        raise ArithmeticError("Non-finite training history.")
    arrays = {
        key: getattr(fit, key).copy() for key in ("x_mean", "x_scale", "y_mean", "y_scale")
    }
    for key, tensor in fit.module.state_dict().items():
        if tensor.dtype != torch.float32 or tensor.device.type != "cpu":
            raise ValueError("Only the CPU float32 network is in scope.")
        arrays[key] = tensor.detach().numpy().copy()
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ArithmeticError("Non-finite trained model.")
    recipe = {
        "architecture": "pod-mlp:v1",
        "config": asdict(NN),
        "weights_id": fingerprint(arrays, "modal-weights.v1"),
        "basis_id": pod.space.fingerprint,
        "training_id": pod.summary()["revision"],
        "torch": str(torch.__version__),
    }

    def predict(s):
        values = fit.predict_matrix([{"s": float(value)} for value in s])
        return pod.space.decode(values)

    return predict, recipe, arrays, fit.loss_history[-1]


def train(physics):
    t0 = clock()
    snapshots, solves = [], []
    with ExitStack() as stack:
        case = Case(physics, None, stack, domain=grid("regular"))
        nodes = describe(case.u, physics)
        sig = signature(nodes, physics)
        for s in TRAIN:
            case.update(s)
            solves.append(case.solve())
            snapshots.append(nodes.sample())
    t1 = clock()
    snapshots = np.stack(snapshots)
    pod = PODInterpolator.fit(TRAIN, snapshots, rank=8)
    common = pod.summary()
    t2 = clock()
    neural, recipe, arrays, loss = fit_network(pod, snapshots)
    t3 = clock()
    predictors, proof = {}, {}
    for name, fn, inputs in (("linear", pod, common), ("neural", neural, recipe)):
        model = sig.bind(
            lambda q, fn=fn: {nodes.encoding.name: fn(q["s"])},
            signature=sig,
            revision=content_fingerprint(inputs),
        )
        # A batch check is not a test of accuracy. Use training points only.
        check = model.check(
            {"s": TRAIN[::8]}, rtol=1e-5, atol=1e-6 * float(np.max(np.abs(snapshots)))
        )
        if not check["compatible"]:
            raise ArithmeticError("Batch-dependent model.")
        predictors[name] = model
        proof[name] = check
    arrays.update(mean=pod.mean, basis=pod.basis, snapshots=snapshots)
    record = {
        "signature": sig.summary(),
        "linear": common,
        "neural": recipe,
        "loss": loss,
        "conformance": proof,
        "solves": solves,
        "snapshots_seconds": t1 - t0,
        "basis_seconds": t2 - t1,
        "network_seconds": t3 - t2,
        "bind_seconds": clock() - t3,
    }
    return case.u, predictors, record, arrays


def references(physics, target):
    t0 = clock()
    values, solves, stored = [], [], []
    with ExitStack() as stack:
        case = Case(physics, None, stack, domain=grid(target))
        layout = describe(case.u, physics).encoding.metadata["nodal_layout"]
        for s in TEST:
            case.update(s)
            solves.append(case.solve())
            ref = case.u.x.array.copy()
            force = case.resultant()
            values.append((ref, force))
            stored.append({"norm": float(np.linalg.norm(ref)), "support": force.tolist()})
    return values, {
        "seconds": clock() - t0,
        "layout": layout,
        "solves": solves,
        "values": stored,
    }


def intact_request(q):
    # This is always a query on the *intact* problem. A different topology
    # receives a restriction of its answer, never a direct prediction.
    return 0.2 <= q["s"][0] <= 0.8


def measure(physics, target, arm, template, models, layout, reference):
    t0 = clock()
    rows = []
    with ExitStack() as stack:
        case = Case(physics, None, stack, domain=grid(target))
        dest = describe(case.u, physics)
        if dest.encoding.metadata["nodal_layout"] != layout:
            raise ValueError("The fine comparison layouts differ.")
        t1 = clock()
        transfer = None
        if arm == "coarse":
            low = Case(physics, None, stack, domain=grid(target, coarse=True))
            transfer = fields.nodal_transfer(low.u, target=case.u)
        if arm in models:
            model = models[arm]
            if target == "regular":
                nodes = dest
            else:
                buffer = fields.empty_like(template)
                nodes = describe(buffer, physics)
                transfer = fields.nodal_transfer(buffer, target=case.u)
            if signature(nodes, physics).fingerprint != model.signature.fingerprint:
                raise ValueError("Model signature or physical problem changed.")
        mapping = None if transfer is None else transfer.summary()
        if mapping is not None and mapping["target_layout"] != layout:
            raise ValueError("Transferred to another target.")
        t2 = clock()
        for i, s in enumerate(TEST):
            before = clock()
            case.update(s)
            after_load = clock()
            seed = source = coarse = None
            if arm == "coarse":
                low.update(s)
                coarse = low.solve()
                source = f"coarse:{target}:16"
            elif arm == "previous" and i:
                seed, source = case.u, f"previous:{TEST[i - 1]}"
            elif arm in models:
                guess = nodes.predict(model, {"s": [s]}, domain=intact_request)
                source = model.model_id
                if transfer is None:
                    seed = fields.unwrap(guess)
                else:
                    fields.assign(buffer, guess)
            after_infer = clock()
            if transfer is not None:
                seed = fields.unwrap(transfer.apply())
            after_map = clock()
            # The previous arm aliases case.u; snapshot it *before* commit.
            prior = None if seed is None else seed.x.array.copy()
            before_solve = clock()
            report = case.solve(seed, source)
            del seed
            if arm in models:
                del guess
            elapsed = clock() - before_solve
            field, force = reference[i]
            prior_error = 1.0 if prior is None else relative(prior, field)
            error = relative(case.u.x.array, field)
            reaction = case.resultant()
            support = relative(reaction, force)
            if max(error, support) > 1e-6:
                raise ArithmeticError((physics, target, arm, s, error, support))
            rows.append(
                {
                    "s": s,
                    "report": report,
                    "coarse_report": coarse,
                    "rhs_seconds": after_load - before,
                    "seed_seconds": after_infer - after_load,
                    "map_seconds": after_map - after_infer,
                    "solve_seconds": elapsed,
                    "seed_error": prior_error,
                    "field_error": error,
                    "reaction_error": support,
                    "support": reaction.tolist(),
                    "difference_norm": float(np.linalg.norm(case.u.x.array - field)),
                }
            )
        t3 = clock()
    del transfer, case, dest
    if arm == "coarse":
        del low
    if arm in models:
        del nodes
        if target != "regular":
            del buffer
    cleanup = clock() - t3
    online = (
        t2
        - t0
        + cleanup
        + sum(
            row[k]
            for row in rows
            for k in ("rhs_seconds", "seed_seconds", "map_seconds", "solve_seconds")
        )
    )
    return {
        "setup_seconds": t1 - t0,
        "plan_seconds": t2 - t1,
        "cleanup_seconds": cleanup,
        "online_seconds": online,
        "cases": rows,
        "layout": layout,
        "mapping": mapping,
    }


def compare(physics, template, models, target):
    values, evidence = references(physics, target)
    rounds = []
    for i in range(len(ARMS)):
        order = ARMS[i:] + ARMS[:i]
        blocks = {
            arm: measure(physics, target, arm, template, models, evidence["layout"], values)
            for arm in order
        }
        rounds.append({"order": order, "blocks": blocks})
    return {"reference": evidence, "rounds": rounds}


def main(output):
    if MPI.COMM_WORLD.size != 1 or PETSc.ScalarType != np.float64:
        raise RuntimeError("Run on one real double PETSc rank.")
    if any(os.getenv(key) != "1" for key in THREADS) or torch.get_num_threads() != 1:
        raise RuntimeError("Set " + ", ".join(THREADS) + " to 1.")
    output.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).parent
    metadata = {
        "sources": {
            f: sha256((here / f).read_bytes()).hexdigest() for f in ("study.py", "transfer.py")
        },
        "options": OPTIONS.summary(),
        "train": TRAIN.tolist(),
        "test": TEST,
        "versions": {
            k: version(k)
            for k in (
                "agentfem",
                "agentfem-learning",
                "torch",
                "numpy",
                "fenics-dolfinx",
                "petsc4py",
            )
        },
        "petsc": PETSc.Sys.getVersion(),
        "threads": {k: os.environ[k] for k in THREADS},
        "problems": {},
    }
    artifacts = {}
    for physics in ("heat", "elasticity"):
        template, models, training, arrays = train(physics)
        targets = {}
        for target in TARGETS:
            targets[target] = compare(physics, template, models, target)
            print(physics, target, "measured", flush=True)
        metadata["problems"][physics] = {"training": training, "targets": targets}
        archive = output / (physics + ".npz")
        with archive.open("xb") as f:
            np.savez_compressed(f, **arrays)
        artifacts[physics] = archive.resolve()
    if any(
        sha256((here / f).read_bytes()).hexdigest() != digest
        for f, digest in metadata["sources"].items()
    ):
        raise RuntimeError("Benchmark source changed during execution.")
    result = results.SimulationResult("transfer-starts", metadata=metadata, artifacts=artifacts)
    path = result.write_manifest(output / "result.json")
    if not verify_manifest(path).verified:
        raise RuntimeError("Manifest integrity failed.")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
