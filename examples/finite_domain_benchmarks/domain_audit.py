"""Recheck expanding traction-loaded domains at fixed target grid spacing."""

import argparse
import json
from itertools import pairwise
from math import sqrt
from pathlib import Path

from convergence_audit import controls, reduce_case, write_tip_table
from ring_audit import audit

from agentfem_learning.neural_fields import xdem


def domain_controls(record):
    """Only domain, corner gauge positions and area-scaled counts may change."""
    settings = controls(record)
    spec = settings["fixed"][0]
    problem = spec["metadata"]["scientific_problem"]
    if problem["name"] not in {
        "griffith_center_crack_domain_limit",
        "two_collinear_cracks_domain_limit",
    }:
        raise ValueError("Expected a traction-loaded domain-limit benchmark.")
    spec["metadata"].pop("scientific_fingerprint")
    domain = problem["domain"]
    bounds = list(domain.pop("bounds"))
    span = bounds[1]
    if span <= 0 or bounds != [-span, span, -span, span] or domain.pop("area") != 4 * span**2:
        raise ValueError("Expected a centered square domain.")
    for condition in problem["conditions"]:
        if condition.get("location") == "point":
            condition["point"] = [x / span for x in condition["point"]]
    for condition in spec["conditions"]:
        if condition["metadata"]["location"] == "point":
            condition["metadata"]["point"] = [x / span for x in condition["metadata"]["point"]]
            condition.pop("on")
    count = settings.pop("integration")
    settings["target_spacing"] = 2 * span / sqrt(count)
    return span, settings


def evaluate(paths):
    if len(paths) < 3:
        raise ValueError("Provide at least three domain sizes.")
    checks = {}
    fixed = None
    for path in paths:
        record = json.loads(path.read_bytes())
        span, settings = domain_controls(record)
        if span in checks or (fixed is not None and fixed != settings):
            raise ValueError("Expected distinct domains at fixed target spacing and controls.")
        fixed = settings
        check = audit(path)
        if record["provenance_seal"]["seal_id"] != check["source_seal"]:
            raise ValueError("Source changed during replay.")
        checks[span] = (record, check)
    cases = []
    rows = []
    for span, (record, check) in sorted(checks.items()):
        meta = record["metadata"]
        cases.append(reduce_case("domain", span, check, meta["stress_intensity"]["reports"]))
        grid = meta["quadrature_topology"]["training"]
        reference_errors = {
            tip["tip_id"]: max(tip["relative_errors"])
            for tip in meta["published_benchmark"]["tips"]
        }
        rows.append(
            {
                "half_span": span,
                "grid_shape": grid["grid_shape"],
                "actual_spacing": [2 * span / n for n in grid["grid_shape"]],
                "point_count": grid["point_count"],
                "reference_errors": reference_errors,
                "worst_reference_error": max(reference_errors.values()),
                "original": meta["published_benchmark"],
                "replay": check,
            }
        )
    expected = rows[0]["original"]["reference"]["expected"]
    report = xdem.XDEMMultiAxisConvergenceReport(
        tuple(cases), required_tip_ids=tuple(expected)
    ).summary()
    return {
        "consistent": report["status"] == "accepted",
        "reference_error_decreases_at_every_tip": all(
            next_row["reference_errors"][tip] < row["reference_errors"][tip]
            for row, next_row in pairwise(rows)
            for tip in expected
        ),
        "target_spacing": fixed["target_spacing"],
        "convergence": report,
        "domains": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tips-csv", type=Path)
    args = parser.parse_args()
    summary = evaluate(args.manifest)
    encoded = json.dumps(summary, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(encoded + "\n")
    if args.tips_csv:
        write_tip_table(summary, args.tips_csv)
    print(summary["convergence"]["status"], summary["convergence"]["axes"][0]["maximum_change"])
    raise SystemExit(0 if summary["consistent"] else 1)
