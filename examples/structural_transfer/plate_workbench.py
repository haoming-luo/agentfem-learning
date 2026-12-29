"""Reviewer-owned plate comparison. Model callables see no reference labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning, provenance, results
from plate_campaign import design
from plate_challenge import reflect_average
from plate_compare import (
    geometry_ids,
    grid_predictor,
    neural_predictor,
    partition,
    plate_regions,
)
from plate_correction import predictors
from plate_screen import probe_positions


def problem():
    return learning.FieldSignature(
        layout="plate-1MPa:two-holes:4x24:ccw:v1",
        inputs=(
            learning.FieldEncoding("radius", "input", "m", shape=()),
            learning.FieldEncoding("spacing", "input", "m", shape=()),
            learning.FieldEncoding(
                "probes",
                "coordinate",
                "m",
                ("x", "y"),
                shape=(2, 192),
                representation="point_samples",
                mesh_policy="registered_mesh_family",
            ),
        ),
        outputs=(
            learning.FieldEncoding(
                "vm",
                "output",
                "Pa",
                shape=(1, 192),
                representation="point_samples",
                mesh_policy="registered_mesh_family",
                metadata={"recovery": "P1 projection"},
            ),
            learning.FieldEncoding(
                "u",
                "output",
                "m",
                ("x", "y"),
                shape=(2, 192),
                representation="point_samples",
                mesh_policy="registered_mesh_family",
            ),
        ),
    )


def named(split):
    ids, (params, points), y = split
    return (
        ids,
        {"radius": params[:, 0], "spacing": params[:, 1], "probes": points.transpose(0, 2, 1)},
        y,
    )


def positions(q):
    params = np.column_stack((q["radius"], q["spacing"]))
    points = q["probes"].transpose(0, 2, 1)
    expected = np.concatenate([probe_positions(*p) for p in params])
    if not np.allclose(expected, points, atol=1e-12, rtol=0):
        raise ValueError("The plate requires registered material probes in the declared order.")
    return params, points


def pod(training, rank=8):
    """Interpolate the modal coefficients, not the reconstructed field."""
    basis, coefficients, shapes = {}, {}, {}
    for name, value in training[2].items():
        shapes[name] = value.shape[1:]
        matrix = value.reshape(len(value), -1)
        basis[name] = np.linalg.svd(matrix, full_matrices=False)[2][:rank]
        coefficients[name] = matrix @ basis[name].T
    interpolate = grid_predictor((*training[:2], coefficients), "linear")

    def predict(q):
        return {
            k: (v @ basis[k]).reshape(len(v), *shapes[k]) for k, v in interpolate(q).items()
        }

    return predict


def review_candidates(root):
    """Build using development data only. Never deploy a rejected training result."""
    spec = problem()
    models, train_ids, validation, sources, _ = predictors(root)
    _, training = partition(root, "training")
    positions(named(training)[1])
    fitted = {
        "linear": models["coarse"],
        "cubic": grid_predictor(training, "cubic"),
        "pod8": pod(training),
        "symmetric": lambda q: reflect_average(q, models["corrected"](q)),
    }
    path = Path(root) / "gino-2026" / "result.json"
    if not provenance.verify_manifest(path).verified:
        raise ValueError("Invalid operator manifest")
    record = json.loads(path.read_bytes())
    partitions = {
        "training": sources["coarse"],
        "validation": sources["validation"],
        "test": None,
    }
    if record["metadata"]["data_quality"]["partition_fingerprints"] != partitions:
        raise ValueError("Operator saw other data")
    seal = record["provenance_seal"]["seal_id"]
    diagnostics = {"seal": seal, "provider_accepted": record["verification"]["acceptable"]}
    if diagnostics["provider_accepted"] is True:
        operator = neural_predictor(path, seal, partitions)

        def checked(q):
            answer = operator(q)
            if not answer.in_domain or answer.source == "high_fidelity_fallback":
                raise ValueError("Unexpected fallback")
            return answer.outputs

        fitted["gino"] = checked

    def bind(key, fn):
        identity = {"recipe": key + ":v1", "training": sources["coarse"]}
        if key == "symmetric":
            identity["anchors"] = sources["anchors"]
        if key == "gino":
            identity["seal"] = seal
        return spec.bind(
            lambda q: fn(positions(q)),
            revision=provenance.content_fingerprint(identity),
            signature=spec,
        )

    bound = {k: bind(k, fn) for k, fn in fitted.items()}
    criteria = {
        "models": bound,
        "training_ids": train_ids,
        "validation": named(validation),
        "limits": {"vm": {"worst_l2": 0.10}, "u": {"worst_l2": 0.05}},
        "regions": lambda q: plate_regions(positions(q)),
        "region_limits": {
            key: {"vm": {"worst_l2": 0.05, "worst_linf": 0.08}}
            for key in ("left_inner", "right_inner", "outer")
        },
        "objective": ("vm", "worst_l2"),
        "objective_regions": ("left_inner", "right_inner", "outer"),
    }
    return criteria, diagnostics


def compare(root, *, expected_plan=None):
    """Commit all probe inputs before any model sees confirmation labels."""
    criteria, diagnostics = review_candidates(root)
    parts = {
        "training": "training",
        "validation": "validation",
        "calibration": "calibration",
        "test": "prospective",
    }
    requests = {}
    for role, split in parts.items():
        params = np.asarray(design(split))
        xy = np.concatenate([probe_positions(*row) for row in params])
        requests[role] = {
            "radius": params[:, 0],
            "spacing": params[:, 1],
            "probes": xy.transpose(0, 2, 1),
        }

    def load(split):
        def reference(ids):
            groups, q, fields = named(partition(root, split)[1])
            if tuple(ids) != tuple(groups):
                raise ValueError("Unexpected reference groups.")
            _, points = positions(q)
            role = "test" if split == "prospective" else split
            np.testing.assert_allclose(points, positions(requests[role])[1], rtol=0, atol=1e-12)
            return groups, requests[role], fields

        return reference

    # Geometry construction and mesh writers may differ by a few ulps.
    # Validate the physical match, then consistently use the declared chart.
    ids, q, fields = criteria["validation"]
    positions(q)
    criteria["validation"] = ids, requests["validation"], fields
    report = learning.evaluate_fields(
        **criteria,
        partition_inputs=requests,
        calibration_ids=geometry_ids(design("calibration")),
        test_ids=geometry_ids(design("prospective")),
        coverage=0.9,
        load_calibration=load("calibration"),
        expected_plan=expected_plan,
        load_test=load("prospective") if expected_plan is not None else None,
    )
    return report, diagnostics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", help="Frozen plan ID, required to open prospective data.")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    report, diagnostics = compare(args.root, expected_plan=args.plan)
    result = results.SimulationResult("plate-comparison")
    result.metadata.update(field_evaluation=report, gino=diagnostics)
    manifest = result.write_manifest(args.output / "result.json")
    seal = provenance.verify_manifest(manifest)
    if not seal.verified:
        raise RuntimeError("Invalid result manifest.")
    print(
        json.dumps(
            {
                "status": report["status"],
                "seal": seal.seal_id,
                "plan": report.get("plan_id"),
                "evaluation": report.get("evaluation_id"),
                "selected": (report["selection"] or {}).get("selected"),
                "gino": diagnostics,
            }
        )
    )
    if report["status"] not in {"frozen", "passed"}:
        raise SystemExit(3)
