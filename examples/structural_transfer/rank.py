"""Select stress-only surrogates. The five new geometries never select a model."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from agentfem import learning, provenance
from neuralop.models import FNO
from operator_case import partitions
from scipy.interpolate import PchipInterpolator, interp1d

from agentfem_learning.neural_operators import load_operator


def read(path, partition):
    with np.load(path) as data:
        size = data["size_m"]
        _, idx = np.unique(size, return_inverse=True)
        mask = {"training": idx % 2 == 0, "validation": idx % 4 == 1, "blind": idx >= 0}[
            partition
        ]
        request = (size[mask], data["load_Pa"][mask] / 1e6, data["points_m"][mask])
        return request, data["vm_recovered_Pa"][mask] / 1e6, float(data["seconds"][mask].sum())


def fit(method, request, values, seed):
    size, load, _ = request
    # Known small-strain linear scaling, not inferred from validation labels.
    unit = values / load[:, None]
    if method.startswith("pod"):
        unique, idx = np.unique(size, return_inverse=True)
        y = np.stack([unit[idx == i].mean(axis=0) for i in range(len(unique))])
        basis = np.linalg.svd(y, full_matrices=False)[2][:6]
        coeff = y @ basis.T
        if method == "pod_linear":
            curve = interp1d(unique, coeff, axis=0, bounds_error=True)
        else:
            curve = PchipInterpolator(unique, coeff, axis=0, extrapolate=False)
        return lambda query: curve(query[0]) @ basis * query[1][:, None]

    torch.manual_seed(seed)
    scale = np.max(unit)
    target = torch.tensor(unit / scale, dtype=torch.float32)

    def encode(query):
        s, _, p = query
        sizes = (s - 0.25) / 0.1
        if method == "mlp":
            return torch.tensor(sizes[:, None], dtype=torch.float32)
        # One registered probe index axis. The ordering is fixed by case.py;
        # these are not arbitrary queries or a claim of topology transfer.
        x = np.stack(
            (p[:, :, 0], p[:, :, 1], np.broadcast_to(sizes[:, None], p.shape[:2])), axis=1
        )
        return torch.tensor(x, dtype=torch.float32)

    if method == "mlp":
        net = torch.nn.Sequential(
            torch.nn.Linear(1, 48),
            torch.nn.Tanh(),
            torch.nn.Linear(48, 48),
            torch.nn.Tanh(),
            torch.nn.Linear(48, 192),
        )
    elif method == "fno":
        net = FNO(n_modes=(24,), in_channels=3, out_channels=1, hidden_channels=16, n_layers=2)
    else:
        raise ValueError(method)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    x = encode(request)
    for _ in range(300):
        opt.zero_grad()
        pred = net(x).reshape_as(target)
        loss = ((pred - target).norm(dim=1) / target.norm(dim=1)).square().mean()
        loss.backward()
        opt.step()
    net.eval()

    @torch.no_grad()
    def predict(query):
        pred = net(encode(query)).reshape(-1, 192).numpy()
        return pred * scale * query[1][:, None]

    return predict


def score(
    root,
    family,
    seed,
    *,
    sizes=None,
    validation_only=False,
    frozen=None,
    folder="blind",
    operators=None,
    reference_plan=None,
):
    folders = ("fine", "refined_mesh") if family == "bracket" else ("structures", "fine")
    train, y, data_cost = read(root / folders[0] / f"{family}.npz", "training")
    valid, reference, _ = read(root / folders[1] / f"{family}.npz", "validation")
    if sizes is None:
        sizes = [0.157, 0.201, 0.249, 0.287, 0.329]
    train_data, val_data, _, _ = partitions(root, family)
    training_id, validation_id = train_data.fingerprint, val_data.fingerprint
    candidate_ids = {}
    recipe = provenance.scientific_input_manifest(
        {"script": Path(__file__), "training": training_id, "seed": seed, "family": family}
    )
    if not recipe["complete"]:
        raise ValueError("Could not fingerprint the model recipe.")
    candidates = {}
    costs = {}

    def add(name, fn, seconds):
        fn(valid)
        times = []
        for _ in range(5):
            start = perf_counter()
            fn(valid)
            times.append(perf_counter() - start)
        costs[name] = {
            "fit_seconds": seconds,
            "validation_batch_seconds": float(np.median(times)),
        }
        candidates[name] = lambda q: {"stress_MPa": fn(q)}

    for name in ("pod_linear", "pod_pchip", "mlp", "fno"):
        start = perf_counter()
        fn = fit(name, train, y, seed)
        add(name, fn, perf_counter() - start)
        candidate_ids[name] = provenance.content_fingerprint(
            {"method": name, "recipe": recipe["fingerprint"]}
        )

    directory = (root / f"operator{seed}" if operators is None else operators) / family
    rejected = {}
    if directory.is_dir():
        manifest = directory / "result.json"
        seal = provenance.verify_manifest(manifest)
        if not seal.verified:
            raise ValueError("GINO training integrity check failed.")
        report = json.loads(manifest.read_bytes())
        meta = report["metadata"]
        splits = meta["data_quality"].get("partition_fingerprints")
        if (
            meta["dataset"]["fingerprint"] != training_id
            or meta["training"]["seed"] != seed
            or meta["data_quality"]["test"] is not None
            or (
                splits is not None
                and splits
                != {"training": training_id, "validation": validation_id, "test": None}
            )
        ):
            raise ValueError("GINO and baseline training protocols do not agree.")
        with np.load(directory / "held_out_fields.npz") as saved:
            np.testing.assert_allclose(saved["reference_0"][:, 0] / 1e6, reference, rtol=1e-5)
            np.testing.assert_allclose(saved["output_queries"], valid[2], atol=1e-6)
        if report["trust_level"] == "verified" and splits is not None:
            op = load_operator(
                manifest,
                expected_seal=seal.seal_id,
                expected_partitions=splits,
                domain=lambda r: bool(
                    np.all(
                        (r["parameters"]["size_m"] >= 0.15)
                        & (r["parameters"]["size_m"] <= 0.35)
                    )
                    and np.all(
                        (r["fields"]["nominal_load"] >= 1e6)
                        & (r["fields"]["nominal_load"] <= 2e6)
                    )
                ),
            )

            def gino(query):
                size, load, points = query
                nominal = np.repeat(load[:, None, None] * 1e6, 192, axis=2)
                result = op.predict(
                    {"nominal_load": nominal},
                    parameters={"size_m": size},
                    input_geometry=points,
                    output_queries=points,
                    output_shapes={"recovered_vm": nominal.shape},
                )
                return result.outputs["recovered_vm"][:, 0] / 1e6

            add("gino", gino, None)
            candidate_ids["gino"] = op.seal_id
        else:
            rejected["gino"] = {
                "reason": "training_not_accepted"
                if report["trust_level"] != "verified"
                else "missing_partition_fingerprints",
                "seal": seal.seal_id,
                "worst_l2": json.loads((directory / "operator_metrics.json").read_text())[
                    "metrics"
                ]["validation_maximum_case_relative_l2_error"],
            }

    def ids(q):
        return [f"{s:.10f}" for s in q[0]]

    def load_blind(planned):
        path = root / folder / f"{family}.npz"
        if reference_plan is not None:
            with np.load(path, allow_pickle=False) as labels:
                if labels["plan_sha256"] != reference_plan or labels["h_m"] != 0.0175:
                    raise ValueError("Mismatched FEM reference provenance.")
        blind, test, _ = read(path, "blind")
        np.testing.assert_array_equal(blind[0], sizes)
        np.testing.assert_array_equal(blind[1], 1.5)
        if blind[2].shape != (len(planned), 192, 2) or not np.isfinite(blind[2]).all():
            raise ValueError("Invalid evaluation probe geometry.")
        return ids(blind), blind, {"stress_MPa": test}

    result = learning.select_field_model(
        candidates,
        training_ids=ids(train),
        validation=(ids(valid), valid, {"stress_MPa": reference}),
        held_out=ids((sizes,)),
        candidate_ids=candidate_ids,
        validation_only=validation_only,
        expected_selection=frozen,
        load_held_out=None if validation_only else load_blind,
        limits={"stress_MPa": {"worst_l2": 0.10}},
        objective=("stress_MPa", "worst_l2"),
    )
    result.update(
        benchmark_cost=costs,
        training_fem_seconds=data_cost,
        rejected=rejected,
        training_dataset=training_id,
        validation_dataset=validation_id,
        family=family,
        seed=seed,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    rows = [score(args.root, family, args.seed) for family in ("plate", "pipe", "bracket")]
    with args.output.open("x") as out:
        json.dump(rows, out, allow_nan=False, indent=2)
