"""Reassess a sealed field on the entire validation quadrature, including tip cells."""

import argparse
import json
from pathlib import Path

from agentfem_learning.neural_fields import xdem
from agentfem_learning.neural_fields.xdem.cut_domain import straight_crack_cut_quadrature
from agentfem_learning.neural_fields.xdem.finite_domain_solver import (
    equilibrium_audit,
    outer_traction_audit,
)


def audit(path):
    record = json.loads(path.read_bytes())
    seal = record["provenance_seal"]["seal_id"]
    problem, field = xdem.load_finite_domain_field(path, expected_seal=seal)
    meta = record["metadata"]
    rule = meta["specification"]["integration"]["validation"]
    topology = straight_crack_cut_quadrature(problem, rule["count"], variant=rule["seed"])
    if topology.fingerprint != meta["quadrature_topology"]["validation"]["fingerprint"]:
        raise ValueError("Reconstructed validation quadrature differs from the original.")
    xmin, xmax, ymin, ymax = problem.domain.bounds
    span = max(xmax-xmin, ymax-ymin)
    parameters = {
        **field.parameters, "length_scale": span,
        "stress_scale": field.parameters["young_modulus"] * field.model.displacement_scale / span,
    }
    report = equilibrium_audit(field.model, topology, parameters)
    count = next(item["count"] for item in meta["specification"]["sampling"] if item["on"] == "boundary")
    outer = outer_traction_audit(field.model, problem, parameters, count=count)
    return {
        "source_seal": seal,
        "passed": max(report["area_rms"], report["legacy_prefix_rms"]) <= 0.10
        and outer["worst_relative_rms"] <= 0.05,
        "outer_traction": outer,
        **report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for path in args.manifests:
        row = audit(path)
        rows.append(row)
        print(path.parent.parent.name, row["legacy_prefix_rms"], row["area_rms"], flush=True)
    with args.output.open("x") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
    raise SystemExit(0 if all(r["passed"] for r in rows) else 1)
