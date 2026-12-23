"""Exercise explicit GINO to FEM routing, including a mixed-domain batch."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from case import solve
from pipe_transfer import annulus, lame

from agentfem_learning.neural_operators import load_operator


def run(manifest):
    record = json.loads(manifest.read_bytes())
    metadata = record["metadata"]["dataset"]["metadata"]
    if (metadata["family"], metadata["coordinate_system"], metadata["coordinate_unit"]) != (
        "pipe",
        "cartesian",
        "m",
    ):
        raise ValueError("Expected the quarter-annulus model in Cartesian metres.")

    def domain(request):
        t = request["parameters"]["size_m"]
        p = request["fields"]["nominal_load"]
        return bool(np.all((0.15 <= t) & (t <= 0.35)) and np.all((1e6 <= p) & (p <= 2e6)))

    solves = []

    def fallback(request):
        result = []
        for size, loads, points in zip(
            request["parameters"]["size_m"],
            request["fields"]["nominal_load"],
            request["output_queries"],
            strict=True,
        ):
            pressure = loads[0, 0]
            if not (
                0.15 <= size <= 0.35 and 0 < pressure <= 2.5e6 and np.all(loads == pressure)
            ):
                raise ValueError("Outside the independent FEM envelope.")
            _, _, stress = solve("pipe", size, pressure, h=0.0175, queries=points)
            solves.append((float(size), float(pressure)))
            result.append(stress)
        return {"recovered_vm": np.stack(result)[:, None]}

    operator = load_operator(
        manifest,
        domain=domain,
        fallback=fallback,
        expected_seal=record["provenance_seal"]["seal_id"],
    )

    def route(sizes, pressures):
        start = len(solves)
        points = np.stack([annulus(t, 8, 24) for t in sizes])
        queries = np.stack([annulus(t, 13, 37) for t in sizes])
        sentinels = np.arange(0, queries.shape[1], 60)
        observation = {}
        fallback_observation = {}

        def check(outputs, record, limit):
            target = np.stack(
                [
                    lame(q[sentinels], t, p)[0]
                    for q, t, p in zip(queries, sizes, pressures, strict=True)
                ]
            )
            actual = outputs["recovered_vm"][:, 0, sentinels]
            record.update(learning.sampled_field_errors(target, actual)["all"])
            return record["worst_l2"] <= limit

        result = operator.predict(
            {
                "nominal_load": np.broadcast_to(
                    np.array(pressures)[:, None, None], (len(sizes), 1, 192)
                )
            },
            parameters={"size_m": np.array(sizes)},
            input_geometry=points,
            output_queries=queries,
            output_shapes={"recovered_vm": (len(sizes), 1, queries.shape[1])},
            check=lambda _, y: check(y, observation, 0.10),
            fallback_check=lambda _, y: check(y, fallback_observation, 0.01),
        )
        mask = np.ones(queries.shape[1], dtype=bool)
        mask[sentinels] = False
        reference = np.stack(
            [lame(q[mask], t, p)[0] for q, t, p in zip(queries, sizes, pressures, strict=True)]
        )
        audit = learning.sampled_field_errors(
            reference, result.outputs["recovered_vm"][:, 0, mask]
        )["all"]
        used_fem = result.source == "high_fidelity_fallback"
        if used_fem and result.diagnostics["fallback_check_passed"] is not True:
            raise ValueError("Unchecked high-fidelity fallback.")
        if len(solves) - start != (len(sizes) if used_fem else 0):
            raise ValueError("Fallback did not cover the complete batch.")
        return {
            "thickness_m": sizes,
            "pressure_pa": pressures,
            "source": result.source,
            "reason": result.diagnostics["fallback_trigger"],
            "sentinels": observation,
            "fallback_sentinels": fallback_observation,
            "audit": audit,
            "fem_cases": len(solves) - start,
            "accepted": audit["worst_l2"] <= (0.01 if used_fem else 0.10),
        }

    batches = [
        route([0.213], [1e6]),
        route([0.213], [1.93e6]),
        # Replay an already documented in-domain failure, not a new holdout.
        route([0.214], [1.55e6]),
        route([0.213, 0.318], [1e6, 2.2e6]),
    ]
    return {
        "training_seal": operator.seal_id,
        "batches": batches,
        "accepted": all(b["accepted"] for b in batches)
        and batches[0]["source"] == "neural_operator"
        and batches[2]["reason"] == "prediction_check_failed"
        and batches[3]["reason"] == "outside_applicability_domain",
        "sentinel_count": 9,
        "audit_count": 472,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.manifest)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for row in report["batches"]:
        print(row["source"], row["reason"], row["audit"]["worst_l2"])
    raise SystemExit(0 if report["accepted"] else 1)
