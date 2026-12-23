# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Heat review protocol. A reviewer needs only NumPy and the paired core."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import datasets, learning

BOUNDARY = "explicit point coordinates and isothermal exterior"
DOMAIN = "sine-110000:plate-.75-1.25m:300K:k10:6-to-7:v1"
LIMIT = 0.25
FIELD = "temperature_rise"
AMPLITUDE = 110_000.0
LIVE = ("0.78913", "0.97237", "1.27237", "1.39237")


def problem():
    # Declared independently of the operator checkpoint.
    field = learning.FieldEncoding
    point = {"representation": "point_samples", "mesh_policy": "registered_mesh_family"}

    def cloud(name, count):
        return field(
            name,
            "coordinate",
            "m",
            ("x", "y"),
            shape=(2, count),
            metadata={"coordinate_system": "cartesian"},
            **point,
        )

    return learning.FieldSignature(
        layout=DOMAIN,
        inputs=(
            field(
                "heat_source",
                "input",
                "W/m^3",
                shape=(1, 36),
                metadata={
                    "location": "source_points",
                    "processing": ["evaluate_source", "sample"],
                },
                **point,
            ),
            field("plate_width", "condition", "m", shape=()),
            cloud("source_points", 36),
            cloud("response_points", 49),
        ),
        outputs=(
            field(
                FIELD,
                "output",
                "K",
                shape=(1, 49),
                metadata={
                    "location": "response_points",
                    "processing": ["sample_temperature", "subtract_reference"],
                    "reference_K": 300.0,
                },
                **point,
            ),
        ),
    )


def groups():
    # Reserve the full development envelope of case.py (default sizes, no
    # refinement) plus the prior replay widths, even the out-of-range probe.
    reserved = (0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 0.90, 1.10, 0.82, 1.03, 1.18, 1.32)
    draw = np.random.default_rng(1223).uniform(0.75, 1.25, 37)
    names = tuple(f"{v:.5f}" for v in (*reserved, *draw))
    if len(set(names).union(LIVE)) != len(names) + len(LIVE):
        raise ValueError("A plate width group was reused.")
    return {
        "training": names[:-37],
        "validation": names[-37:-31],
        "calibration": names[-31:-12],
        "test": names[-12:],
    }


def cloud(width, n):
    axis = np.linspace(0.025, 0.975, n)
    grid = np.array(np.meshgrid(axis, axis, indexing="ij")).reshape(2, -1)
    return grid[None] * np.column_stack((width, np.ones_like(width)))[:, :, None]


def sine(points, width):
    return np.sin(np.pi * points[:, 0] / width[:, None]) * np.sin(np.pi * points[:, 1])


def inputs(ids):
    width = np.asarray(ids, dtype=float)
    points = cloud(width, 6)
    return {
        "plate_width": width,
        "source_points": points,
        "response_points": cloud(width, 7),
        "heat_source": AMPLITUDE * sine(points, width)[:, None, :],
    }


def physical(q):
    width = q["plate_width"]
    if np.any(width <= 0):
        return False
    expected = inputs(width)
    return all(np.array_equal(q[name], expected[name]) for name in expected)


def domain(q):
    width = q["plate_width"]
    return bool(np.all((width >= 0.75) & (width <= 1.25)) and physical(q))


def exact(q):
    if not physical(q):
        raise ValueError("Reference requires the declared sine source and coordinates.")
    width = q["plate_width"]
    factor = AMPLITUDE / (10 * np.pi**2 * (width**-2 + 1))
    return {FIELD: (factor[:, None] * sine(q["response_points"], width))[:, None, :]}


def labels(ids):
    request = inputs(ids)
    return ids, request, exact(request)


def review(models):
    g = groups()
    # 'training' pins exclusions at the review layout, not an archival
    # replacement for the fitted 6x6 FE data (pinned in the training seal).
    options = {
        "training_ids": g["training"],
        "validation": labels(g["validation"]),
        "calibration_ids": g["calibration"],
        "test_ids": g["test"],
        "partition_inputs": {k: inputs(v) for k, v in g.items()},
        "limits": {FIELD: {"worst_l2": LIMIT}},
        "objective": (FIELD, "worst_l2"),
        "coverage": 0.9,
        "load_calibration": labels,
    }
    frozen = learning.evaluate_fields(models, **options)
    if frozen["status"] != "frozen":
        return frozen
    return learning.evaluate_fields(
        models, **options, expected_plan=frozen["plan_id"], load_test=labels
    )


def replay(directory, pins):
    if set(pins) != {"gino", "linear"}:
        raise ValueError("Pin both submitted answer sets.")
    spec = problem()
    models = {
        name: spec.bind_submission(
            datasets.ScientificFieldDataset.read(directory / name), expected_fingerprint=pin
        )
        for name, pin in pins.items()
    }
    return review(models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gino", required=True)
    parser.add_argument("--linear", required=True)
    args = parser.parse_args()
    evidence = replay(args.directory, {"gino": args.gino, "linear": args.linear})
    print(json.dumps(evidence, allow_nan=False))
    if not evidence["accepted"]:
        raise SystemExit(1)
