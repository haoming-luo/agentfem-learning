"""Re-integrate sealed XDEM fields on shifted rings without retraining."""

import argparse
import json
from pathlib import Path

from agentfem_learning.neural_fields import xdem
from agentfem_learning.neural_fields.xdem._quality import energy_errors
from agentfem_learning.neural_fields.xdem.benchmarks import sif_ordering


def audit(path):
    record = json.loads(path.read_bytes())
    seal = record["provenance_seal"]["seal_id"]
    problem, field = xdem.load_finite_domain_field(path, expected_seal=seal)
    reference = xdem.PublishedSIFReference2D.from_summary(problem.metadata["reference"])
    options = {
        "radius_fractions": (0.2, 0.35, 0.5, 0.65),
        "radial_count": 36,
        "angular_count": 144,
        "relative_path_tolerance": 0.08,
    }
    plan = xdem.tip_integration_plan(
        problem.cracks, bounds=problem.domain.bounds, tip_ids=problem.active_tip_ids, **options
    )
    reports = xdem.stress_intensity_reports(
        field, cracks=problem.cracks, material=problem.material, plan=plan
    )
    comparison = reference.compare(reports, scale=problem.metadata["reference_scale"])
    original = record["metadata"]["published_benchmark"]
    energy = energy_errors(problem, {q["name"]: q["value"] for q in record["quantity_records"]})
    topology = record["metadata"]["quadrature_topology"]
    bulk = topology.get("validation_equilibrium")
    outer = topology.get("outer_traction")
    if bulk is None or outer is None:
        from equilibrium_audit import audit as audit_bulk

        bulk = audit_bulk(path)
        outer = bulk["outer_traction"]
        if bulk["source_seal"] != seal:
            raise ValueError("Source changed during the bulk check.")
    if bulk["quadrature"] != topology["validation"]["fingerprint"]:
        raise ValueError("Bulk check is for a different validation grid.")
    bulk_ok = bulk["area_rms"] <= 0.10 and bulk["legacy_prefix_rms"] <= 0.10
    prior = {row["tip_id"]: row for row in original["tips"]}
    ordering = sif_ordering(original["tips"])
    expected_ids = set(reference.expected)
    if not expected_ids == set(prior) == {r.tip_id for r in reports.reports}:
        raise ValueError("Inconsistent reference, original or replayed tips.")
    drift = max(
        abs(tip[key] - prior[tip["tip_id"]][key]) / max(1.0, abs(tip[target]))
        for tip in comparison["tips"]
        for key, target in (("actual_k_i", "expected_k_i"), ("actual_k_ii", "expected_k_ii"))
    )
    original_ok = (
        record["trust_level"] == "verified"
        and record["verification"]["acceptable"] is True
        and original["status"] == "accepted"
    )
    return {
        "source_seal": seal,
        "source_accepted": original_ok,
        "original_ordering": ordering,
        "validation_equilibrium": bulk,
        "outer_traction": outer,
        "energy_errors": energy,
        "plan": options,
        "shifted": comparison,
        "reports": reports.summary(),
        "maximum_normalized_drift": drift,
        "consistent": original_ok
        and ordering["preserved"]
        and max(energy.values()) <= 0.03
        and bulk_ok
        and outer["worst_relative_rms"] <= 0.05
        and comparison["status"] == "accepted"
        and drift <= reference.relative_tolerance,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [audit(path) for path in args.manifest]
    encoded = json.dumps(rows, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(encoded + "\n")
    for path, row in zip(args.manifest, rows, strict=True):
        print(path, row["consistent"], row["maximum_normalized_drift"])
    raise SystemExit(0 if all(row["consistent"] for row in rows) else 1)
