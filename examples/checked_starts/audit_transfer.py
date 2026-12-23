# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline review: no producer, Torch, FEM, MPI or companion imports."""

import argparse
import json
import math
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from agentfem import learning, results
from agentfem.provenance import content_fingerprint, scientific_input_manifest, verify_manifest

TRAIN = np.linspace(0.2, 0.8, 17)
TEST = [0.218, 0.322, 0.404, 0.549, 0.681, 0.789]
PHYSICS = ("heat", "elasticity")
ARMS = ["zero", "previous", "coarse", "linear", "neural"]
CHECKS = {"regular": 6144, "remesh": 13824, "hole": 12960}  # cell-local interpolation points
POLICY = {"ksp_type": "cg", "pc_type": "jacobi", "rtol": 1e-9, "atol": 1e-12, "max_it": 2000}
CONFIG = {
    "hidden_layers": [32, 32],
    "epochs": 1500,
    "batch_size": 17,
    "learning_rate": 0.005,
    "activation": "tanh",
    "seed": 20261223,
    "device": "cpu",
    "weight_decay": 0.0,
    "verbose_every": None,
}
TIMES = ("rhs_seconds", "seed_seconds", "map_seconds", "solve_seconds")
SETUP = ("setup_seconds", "plan_seconds", "cleanup_seconds")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    require(type(x) in (int, float) and math.isfinite(x) and x >= 0, "Invalid measurement.")
    return x


def close(x, y):
    require(
        math.isclose(number(x), number(y), rel_tol=1e-10, abs_tol=1e-18), "Accounting mismatch."
    )


def digest(data, label):
    m = scientific_input_manifest(data, label=label)
    require(m["complete"], "Unidentified inputs.")
    return m["fingerprint"]


def arrays_for(raw, components):
    shape = (components, 1089)
    expected = {
        "snapshots": (17, *shape),
        "mean": shape,
        "basis": (8, components * 1089),
        "x_mean": (1,),
        "x_scale": (1,),
        "y_mean": (8,),
        "y_scale": (8,),
        "0.weight": (32, 1),
        "2.weight": (32, 32),
        "4.weight": (8, 32),
        "0.bias": (32,),
        "2.bias": (32,),
        "4.bias": (8,),
    }
    with ZipFile(BytesIO(raw)) as z:
        require(
            sorted(z.namelist()) == sorted(k + ".npy" for k in expected)
            and sum(item.file_size for item in z.infolist()) < 2_000_000,
            "Unexpected array inventory.",
        )
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        arrays = {k: z[k] for k in expected}
    for k, shape in expected.items():
        array = arrays[k]
        require(
            array.shape == shape
            and array.dtype == (np.float32 if "." in k else np.float64)
            and np.isfinite(array).all(),
            "Bad shape, dtype or values: " + k,
        )
    return arrays


def checked(solve, source=None):
    return results.audit_linear_solve(
        solve, solver=POLICY, source=source, retry_from_zero=source is not None
    )


def replay_neural(positions, arrays):
    """Reconstruct the fixed tanh architecture, without unpickling executable code."""
    x = np.asarray(positions)
    require(
        x.ndim == 1
        and x.size > 0
        and x.dtype.kind in "iuf"
        and not np.ma.isMaskedArray(positions)
        and np.all((0.2 <= x) & (x <= 0.8)),
        "Expected source positions inside the intact-plate training interval.",
    )
    z = (
        ((x.astype(float)[:, None] - 0.2) / (0.8 - 0.2) - arrays["x_mean"]) / arrays["x_scale"]
    ).astype(np.float32)
    for i in (0, 2, 4):
        z = z @ arrays[f"{i}.weight"].T + arrays[f"{i}.bias"]
        if i != 4:
            z = np.tanh(z)
    modes = z * arrays["y_scale"] + arrays["y_mean"]
    mean = arrays["mean"]
    fields = (modes @ arrays["basis"]).reshape(len(x), *mean.shape) + mean
    require(np.isfinite(fields).all(), "Non-finite network output.")
    return fields


def check_models(training, physics, arrays):
    fields = arrays["snapshots"]
    basis, mean = arrays["basis"], arrays["mean"]
    weights = {k: v for k, v in arrays.items() if k not in ("snapshots", "mean", "basis")}
    require(np.array_equal(mean, fields.mean(axis=0)), "Changed mean.")
    require(np.allclose(basis @ basis.T, np.eye(8), atol=1e-12, rtol=0), "Nonorthogonal basis.")
    delta = (fields - mean).reshape(17, -1)
    codes = delta @ basis.T
    retained = (np.linalg.norm(codes) / np.linalg.norm(delta)) ** 2
    close(float(retained), training["linear"]["retained_fraction"])
    for k, x in (("x", ((TRAIN - 0.2) / 0.6)[:, None]), ("y", codes)):
        scale = x.std(axis=0)
        require(
            np.allclose(
                weights[k + "_scale"],
                np.where(scale > np.finfo(float).eps, scale, 1.0),
                rtol=1e-10,
                atol=1e-20,
            )
            and np.max(np.abs(x.mean(axis=0) - weights[k + "_mean"]))
            <= 1e-12 * np.max(np.abs(x)),
            "Changed training normalization.",
        )
    basis_id = digest({"mean": mean, "basis": basis}, "euclidean-pod-basis.v1")
    training_id = digest(
        {"parameters": TRAIN, "fields": fields, "rank": 8, "length_scale": None},
        "centred-pod-interpolation.v1",
    )
    linear, neural = training["linear"], training["neural"]
    require(
        linear["basis_id"] == neural["basis_id"] == basis_id
        and linear["revision"] == neural["training_id"] == training_id
        and linear["interpolation"] == "linear"
        and linear["length_scale"] is None
        and linear["cases"] == 17
        and linear["rank"] == 8
        and linear["field_shape"] == list(mean.shape)
        and linear["range"] == [0.2, 0.8]
        and neural["architecture"] == "pod-mlp:v1"
        and neural["config"] == CONFIG
        and neural["weights_id"] == digest(weights, "modal-weights.v1"),
        "Decoder, model recipe, training set or weights changed.",
    )
    sig = learning.FieldSignature.from_summary(training["signature"])
    output = sig.outputs[0]
    require(
        len(sig.inputs) == len(sig.outputs) == 1
        and sig.layout == f"intact-{physics}:gaussian-load:v1"
        and (sig.inputs[0].name, sig.inputs[0].unit, tuple(sig.inputs[0].shape))
        == ("s", "m", ())
        and (output.name, output.unit, tuple(output.components))
        == (("rise", "K", ()) if physics == "heat" else ("displacement", "m", ("x", "y")))
        and tuple(output.shape) == mean.shape
        and output.metadata["coordinate_unit"] == "m"
        and output.metadata["order"] == "component,block_dof"
        and output.metadata["location"] == "nodal",
        "Wrong physical signature.",
    )
    ids = {}
    for key in ("linear", "neural"):
        model_id = content_fingerprint(
            {"signature": sig.fingerprint, "revision": content_fingerprint(training[key])}
        )
        proof = training["conformance"][key]
        require(
            proof["model_id"] == model_id
            and proof["compatible"] is True
            and proof["count"] == 3
            and proof["checks"]
            == {c: {output.name: True} for c in ("repeat", "reverse", "individual")},
            "Model identity or conformance mismatch.",
        )
        ids[key] = model_id
    require(len(training["solves"]) == 17, "Missing training case.")
    for solve in training["solves"]:
        checked(solve)
    number(training["loss"])
    return ids, output.metadata["nodal_layout"]


def check_mapping(mapping, arm, target, origin, layout):
    if arm == "coarse" or (arm in ARMS[3:] and target != "regular"):
        require(
            isinstance(mapping, dict)
            and mapping["checked_points"] == CHECKS[target]
            and mapping["target_layout"] == layout
            and mapping["kind"] == "nonmatching_affine_nodal"
            and mapping["scope"] == "interpolation_points_only"
            and mapping["partition_specific"] is True
            and number(mapping["max_reference_violation"])
            <= mapping["reference_tolerance"]
            == 1e-12
            and mapping["source_layout"] != layout
            and isinstance(mapping["source_layout"], str)
            and mapping["source_layout"].startswith("sha256:")
            and ((mapping["source_layout"] == origin) == (arm != "coarse")),
            "Invalid point coverage or layout.",
        )
    else:
        require(mapping is None, "Unexpected transfer.")


def support(values, n):
    v = np.asarray(values)
    require(
        v.dtype.kind == "f" and v.shape == (n,) and np.isfinite(v).all(), "Invalid support."
    )
    return v


def quality(row, baseline, n):
    ref = support(baseline["support"], n)
    force = support(row["support"], n)
    scale = float(np.linalg.norm(ref))
    norm = number(baseline["norm"])
    require(scale > 0 and norm > 0, "Empty reference.")
    close(float(np.linalg.norm(force - ref)) / scale, row["reaction_error"])
    close(number(row["difference_norm"]) / norm, row["field_error"])
    require(
        max(row["field_error"], row["reaction_error"]) <= 1e-6, "Field or reaction gate failed."
    )
    number(row["seed_error"])


def charge(block):
    stages = {key: number(block[key]) for key in SETUP}
    for key in TIMES:
        stages[key] = sum(number(row[key]) for row in block["cases"])
    cost = sum(stages.values())
    close(cost, block["online_seconds"])
    require(cost > 0, "Missing online cost.")
    return cost, stages


def summarize(problem, target, ids, origin, n):
    data = problem["targets"][target]
    ref = data["reference"]
    layout = ref["layout"]
    require(
        (layout == origin) == (target == "regular")
        and len(ref["values"]) == len(ref["solves"]) == len(TEST),
        "Changed reference layout or sample count.",
    )
    number(ref["seconds"])
    for record in ref["solves"]:
        checked(record)
    require(len(data["rounds"]) == 5, "Missing paired round.")
    for i, r in enumerate(data["rounds"]):
        require(
            r["order"] == ARMS[i:] + ARMS[:i] and set(r["blocks"]) == set(ARMS),
            "Wrong arm or order.",
        )
    summary, times = {}, {}
    for arm in ARMS:
        seconds = []
        fine = low = retries = 0
        rows, ratios = [], []
        stages = {key: [] for key in SETUP + TIMES}
        for r in data["rounds"]:
            block = r["blocks"][arm]
            require(
                block["layout"] == layout and [v["s"] for v in block["cases"]] == TEST,
                "Query or layout mismatch.",
            )
            check_mapping(block["mapping"], arm, target, origin, layout)
            cost, charged = charge(block)
            for k, value in charged.items():
                stages[k].append(value)
            seconds.append(cost)
            for j, row in enumerate(block["cases"]):
                rows.append(row)
                source = ids.get(arm)
                if arm == "previous" and j:
                    source = f"previous:{TEST[j - 1]}"
                if arm == "coarse":
                    cold = checked(row["coarse_report"])
                    low += cold["iterations"]
                    ratios.append(cold["residual_ratio"])
                    source = f"coarse:{target}:16"
                else:
                    require(row["coarse_report"] is None, "Unexpected low-order solve.")
                solve = checked(row["report"], source)
                fine += solve["iterations"]
                retries += solve["retries"]
                ratios.append(solve["residual_ratio"])
                require(
                    row["report"]["rhs_norm"] == ref["solves"][j]["rhs_norm"], "RHS mismatch."
                )
                if source is None:
                    require(row["seed_error"] == 1.0, "Wrong cold seed.")
                quality(row, ref["values"][j], n)
        times[arm] = seconds
        summary[arm] = {
            "rounds_seconds": seconds,
            "median_seconds": median(seconds),
            "median_stages": {k: median(v) for k, v in stages.items()},
            "median_seed_error": median(r["seed_error"] for r in rows),
            "worst_field": max(r["field_error"] for r in rows),
            "worst_reaction": max(r["reaction_error"] for r in rows),
            "worst_residual_ratio": max(ratios),
            "fine_iterations": fine,
            "coarse_iterations": low,
            "retries": retries,
        }
    return {
        "layout": layout,
        "median_ratio": median(times["zero"]) / median(times["neural"]),
        "beats_all": all(
            y < x for arm in ARMS[:-1] for x, y in zip(times[arm], times["neural"], strict=True)
        ),
        "arms": summary,
    }


def review(path, here):
    raw = path.read_bytes()
    doc = json.loads(raw)
    expected = {p: p + ".npz" for p in PHYSICS}
    require(
        doc["artifacts"] == expected
        and all(
            not (path.parent / name).is_symlink()
            and (path.parent / name).is_file()
            and (path.parent / name).stat().st_size < 2_000_000
            for name in expected.values()
        )
        and verify_manifest(path).verified
        and raw == path.read_bytes(),
        "Invalid manifest.",
    )
    meta = doc["metadata"]
    require(
        meta["sources"]
        == {
            f: sha256((here / f).read_bytes()).hexdigest() for f in ("study.py", "transfer.py")
        },
        "Producer versions differ.",
    )
    require(
        set(meta["problems"]) == set(PHYSICS)
        and meta["test"] == TEST
        and meta["train"] == TRAIN.tolist()
        and all(meta["options"][k] == v for k, v in POLICY.items())
        and meta["threads"]
        == {
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
        "Study protocol changed.",
    )
    report = {"sha256": sha256(raw).hexdigest(), "physics": {}}
    for n, physics in enumerate(PHYSICS, 1):
        problem = meta["problems"][physics]
        train = problem["training"]
        require(set(problem["targets"]) == set(CHECKS), "Wrong targets.")
        data = (path.parent / expected[physics]).read_bytes()
        require(
            any(
                a["name"] == physics
                and a["path"] == expected[physics]
                and a["sha256"] == sha256(data).hexdigest()
                for a in doc["provenance_seal"]["artifacts"]
            ),
            "Array digest changed.",
        )
        arrays = arrays_for(data, n)
        require(
            train["neural"]["torch"] == meta["versions"]["torch"], "Torch runtime mismatch."
        )
        ids, origin = check_models(train, physics, arrays)
        # Compare to the solver's saved norm *before* correction on the matching
        # mesh. Do not claim an exact label check from a norm. No test fields
        # were stored. Complete field replay requires an independent solve.
        decoded = replay_neural(TEST, arrays).reshape(len(TEST), -1)
        fixed = problem["targets"]["regular"]
        for i, pred in enumerate(decoded):
            norm = number(fixed["reference"]["values"][i]["norm"])
            distance = (
                number(fixed["rounds"][0]["blocks"]["neural"]["cases"][i]["seed_error"]) * norm
            )
            # Triangle inequality, allowing for float32 implementation differences.
            require(
                abs(np.linalg.norm(pred) - norm) <= distance + 1e-5 * norm,
                "Replayed seed norm inconsistent with the claimed discrepancy.",
            )
        targets = {t: summarize(problem, t, ids, origin, n) for t in CHECKS}
        require(len({v["layout"] for v in targets.values()}) == len(CHECKS), "Reused mesh.")
        offline = sum(
            number(train[k + "_seconds"]) for k in ("snapshots", "basis", "network", "bind")
        )
        reference = sum(problem["targets"][t]["reference"]["seconds"] for t in CHECKS)
        report["physics"][physics] = {
            "ids": ids,
            "offline_seconds": offline,
            "reference_seconds": reference,
            "targets": targets,
        }
    all_targets = [t for p in report["physics"].values() for t in p["targets"].values()]
    report["beats_all"] = all(t["beats_all"] for t in all_targets)
    report["online_seconds"] = sum(
        sum(arm["rounds_seconds"]) for t in all_targets for arm in t["arms"].values()
    )
    report["worst"] = {
        key: max(arm["worst_" + key] for t in all_targets for arm in t["arms"].values())
        for key in ("field", "reaction", "residual_ratio")
    }
    report["solves"] = 2 * 17 + len(all_targets) * len(TEST) * (1 + len(ARMS) * (len(ARMS) + 1))
    report["retries"] = sum(arm["retries"] for t in all_targets for arm in t["arms"].values())
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--sources", type=Path, default=Path(__file__).parent)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = review(args.manifest, args.sources)
    if args.output:
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
    for physics, problem in report["physics"].items():
        for target, data in problem["targets"].items():
            print(
                physics,
                target,
                "median ms",
                {k: round(1e3 * v["median_seconds"], 2) for k, v in data["arms"].items()},
                "neural wins all rounds",
                data["beats_all"],
            )
    print("solves", report["solves"], "additional attempts", report["retries"])
