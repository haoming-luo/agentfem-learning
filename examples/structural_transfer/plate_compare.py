"""Select on two-hole validation cases; evaluate only one predictor on the test set."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import datasets, learning, provenance
from plate_campaign import design
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

from agentfem_learning.neural_operators import load_operator


def geometry_ids(params):
    return [f"{r:.10f}-{d:.10f}" for r, d in params]


def plate_regions(request):
    params, points = request
    size, spacing = params.T
    x = points[..., 0] - 1.5
    y = points[..., 1] - 0.5
    radius = np.hypot(abs(x) - spacing[:, None] / 2, y)
    first = np.isclose(radius - size[:, None], 0.018)
    regions = {"left_inner": first & (x < 0), "right_inner": first & (x > 0), "outer": ~first}
    if not all(np.all(regions[name].sum(axis=1) == 24) for name in ("left_inner", "right_inner")):
        raise ValueError("Expected 24 registered probes 18 mm from each hole.")
    return regions


def partition(root, name):
    data = datasets.ScientificFieldDataset.read(root / name / "fields")
    params = np.column_stack([data.parameters[k] for k in ("radius", "spacing")])
    order = np.lexsort((params[:, 1], params[:, 0]))
    np.testing.assert_allclose(params[order], design(name), rtol=0, atol=1e-12)
    ids = geometry_ids(params[order])
    fields = {k: data.fields[k][order] for k in ("vm", "u")}
    np.testing.assert_array_equal(data.fields["nominal"], 1e6)
    return data.fingerprint, (ids, (params[order], data.coordinates["probes"][order]), fields)


def grid_predictor(training, method):
    _, (params, _), fields = training
    axes = tuple(np.unique(v) for v in params.T)
    shape = tuple(map(len, axes))
    # Direct solve avoids an absolute iterative tolerance dominating tiny displacements.
    kwargs = {"solver": spsolve} if method == "cubic" else {}
    predictors = {
        name: RegularGridInterpolator(
            axes, values.reshape(*shape, *values.shape[1:]), method=method, **kwargs
        )
        for name, values in fields.items()
    }
    return lambda request: {k: f(request[0]) for k, f in predictors.items()}


def neural_predictor(path, seal, partitions):
    op = load_operator(
        path,
        expected_seal=seal,
        expected_partitions=partitions,
        domain=lambda req: bool(
            np.all(
                (0.15 <= req["parameters"]["radius"]) & (req["parameters"]["radius"] <= 0.35)
            )
            and np.all(
                (1 <= req["parameters"]["spacing"]) & (req["parameters"]["spacing"] <= 1.6)
            )
            and np.all(req["fields"]["nominal"] == 1e6)
        ),
    )

    def predict(request):
        params, points = request
        n = len(params)
        return op.predict(
            {"nominal": np.full((n, 1, 192), 1e6)},
            parameters={"radius": params[:, 0], "spacing": params[:, 1]},
            input_geometry=points,
            output_queries=points,
            output_shapes={"vm": (n, 1, 192), "u": (n, 2, 192)},
        )

    return predict


def compare(root):
    train_id, training = partition(root, "training")
    valid_id, validation = partition(root, "validation")
    candidates = {m: grid_predictor(training, m) for m in ("linear", "cubic")}
    diagnostics = {}
    for key in ("gino-2026", "gino-2027"):
        path = root / key / "result.json"
        if not provenance.verify_manifest(path).verified:
            raise ValueError(f"Failed artifact integrity verification: {key}.")
        result = json.loads(path.read_bytes())
        if result["metadata"]["dataset"]["fingerprint"] != train_id:
            raise ValueError("Wrong training data for this model.")
        metrics = json.loads((path.parent / "operator_metrics.json").read_bytes())["metrics"]
        diagnostics[key] = {
            "accepted_by_provider": result["verification"]["acceptable"],
            "validation_worst": {
                name: metrics[f"validation_{name}_maximum_case_relative_l2_error"]
                for name in ("vm", "u")
            },
        }
        splits = result["metadata"]["data_quality"].get("partition_fingerprints")
        if splits is not None and splits != {
            "training": train_id, "validation": valid_id, "test": None
        }:
            raise ValueError(f"Unexpected training or evaluation data for {key}.")
        diagnostics[key]["partition_identity_verified"] = splits is not None
        if result["verification"]["acceptable"] is True and splits is not None:
            candidates[key] = neural_predictor(
                path, result["provenance_seal"]["seal_id"], splits
            )

    identities = {"training": train_id, "validation": valid_id}

    def load_test(ids):
        test_id, test = partition(root, "test")
        identities["test"] = test_id
        return test

    report = learning.select_field_model(
        candidates,
        training_ids=training[0],
        validation=validation,
        held_out=geometry_ids(design("test")),
        load_held_out=load_test,
        limits={"vm": {"worst_l2": 0.10}, "u": {"worst_l2": 0.05}},
        objective=("vm", "worst_l2"),
    )
    report["provider_checks"] = diagnostics
    report["datasets"] = identities
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = compare(args.root)
    with (args.root / "comparison.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["selected"], report["held_out"], report["provider_checks"])
    raise SystemExit(0 if report["accepted"] else 1)
