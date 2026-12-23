"""Change only input sampling and point ordering; fixed analytic output queries."""

import argparse
import json
from pathlib import Path

import numpy as np
from pipe_transfer import annulus, errors, lame

from agentfem_learning.neural_operators import load_operator


def evaluate(manifest):
    record = json.loads(manifest.read_bytes())
    meta = record["metadata"]["dataset"]["metadata"]
    if (meta["family"], meta["coordinate_unit"], meta["coordinate_system"]) != (
        "pipe",
        "m",
        "cartesian",
    ):
        raise ValueError("Expected registered quarter-annulus, Cartesian metres.")
    sizes = np.array([0.158, 0.184, 0.229, 0.267, 0.312, 0.348])
    operator = load_operator(
        manifest,
        expected_seal=record["provenance_seal"]["seal_id"],
        domain=lambda r: bool(
            np.all(r["fields"]["nominal_load"] == 1e6)
            and np.array_equal(r["parameters"]["size_m"], sizes)
        ),
    )
    queries = np.stack([annulus(s, 13, 37) for s in sizes])
    exact = np.stack([lame(q, s, 1e6)[0] for q, s in zip(queries, sizes, strict=True)])

    def predict(points):
        result = operator.predict(
            {"nominal_load": np.full((len(sizes), 1, points.shape[1]), 1e6)},
            parameters={"size_m": sizes},
            input_geometry=points,
            output_queries=queries,
            output_shapes={"recovered_vm": (len(sizes), 1, queries.shape[1])},
        )
        if not result.in_domain or result.source == "high_fidelity_fallback":
            raise ValueError("No surrogate evidence for this batch.")
        return result.outputs["recovered_vm"][:, 0]

    rows = {}
    for nr, nt in ((8, 24), (4, 12), (12, 36), (16, 48)):
        points = np.stack([annulus(s, nr, nt) for s in sizes])
        estimated = predict(points)
        if not rows:
            baseline = estimated
        order = np.random.default_rng(2026).permutation(nr * nt)
        permuted = predict(points[:, order])
        err = errors(estimated, exact)
        sensitivity = errors(estimated, baseline)
        equivariance = errors(permuted, estimated)
        rows[f"{nr}x{nt}"] = {
            "relative_l2": err,
            "change_from_192": sensitivity,
            "input_permutation": equivariance,
            "accepted": max(err) <= 0.10 and max(equivariance) <= 5e-5,
        }
    return {
        "training_seal": operator.seal_id,
        "thickness_m": sizes.tolist(),
        "pressure_Pa": 1e6,
        "queries": queries.shape[1],
        "samples": rows,
        "accepted": all(row["accepted"] for row in rows.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.manifest)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for label, row in report["samples"].items():
        print(
            label,
            *(max(row[k]) for k in ("relative_l2", "change_from_192", "input_permutation")),
        )
    raise SystemExit(0 if report["accepted"] else 1)
