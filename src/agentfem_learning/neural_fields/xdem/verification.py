"""Recompute finite-domain diagnostics from records without network inference."""

import json
from pathlib import Path

from agentfem import provenance


def _rebuild_tips(problem, details):
    """Use AgentFEM's ring reducer, not copied averages or pass flags."""
    from agentfem import fracture

    plan = details["integration_plan"]
    if not (
        details["crack_fingerprint"] == plan["crack_fingerprint"] == problem.cracks.fingerprint
        and set(plan["radii_by_tip"]) == set(problem.active_tip_ids)
        and 0 < plan["relative_path_tolerance"] <= 0.08
    ):
        raise ValueError("Invalid integration plan for the declared geometry.")
    tips = {}
    for row in details["reports"]:
        tip = row["tip_id"]
        reduced = fracture.stress_intensity_report(
            crack=problem.cracks,
            tip_id=tip,
            integration_radii=plan["radii_by_tip"][tip],
            k_i=row["K_I_by_radius"],
            k_ii=row["K_II_by_radius"],
            j_integral=row["J_by_radius"],
            relative_path_tolerance=plan["relative_path_tolerance"],
        )
        expected = json.loads(json.dumps(reduced.summary(), allow_nan=False))
        for key in (
            "integration_radii",
            "K_I",
            "K_II",
            "J",
            "path_variation",
            "status",
            "crack_id",
            "coordinate_system",
        ):
            if row[key] != expected[key]:
                raise ValueError(f"Inconsistent {key} at tip {tip}.")
        if tip in tips:
            raise ValueError("Duplicate tip evidence.")
        tips[tip] = reduced
    return tips


def _check_finite_domain_record(manifest):
    """Reapply the current scientific gate, not just the historical status."""
    from types import SimpleNamespace

    from ._quality import energy_errors, field_checks
    from .benchmarks import PublishedSIFReference2D
    from .finite_domain_solver import problem_from_spec

    meta = manifest["metadata"]
    problem = problem_from_spec(SimpleNamespace(metadata=meta["specification"]["metadata"]))
    raw = manifest["quantity_records"]
    metrics = {q["name"]: q["value"] for q in raw}
    if len(metrics) != len(raw) or any(type(v) not in (int, float) for v in metrics.values()):
        raise ValueError("Duplicate or nonnumeric finite-domain quantities.")
    grid = meta["quadrature_topology"]
    audit = grid["validation_equilibrium"]
    valid = grid["validation"]
    count = valid["point_count"]
    if not (
        type(count) is int
        and count > 0
        and type(audit["point_count"]) is int
        and audit["point_count"] == count
        and valid["fingerprint"]
        and audit["quadrature"] == valid["fingerprint"]
        and metrics["area_equilibrium_residual"] == audit["area_rms"]
        and metrics["prefix_equilibrium_residual"] == audit["legacy_prefix_rms"]
        and metrics["relative_equilibrium_residual"]
        == max(audit["area_rms"], audit["legacy_prefix_rms"])
        and min(audit["area_rms"], audit["legacy_prefix_rms"]) >= 0
        and metrics["relative_outer_traction_error"]
        == grid["outer_traction"]["worst_relative_rms"]
    ):
        raise ValueError("Inconsistent validation grid or traction evidence.")
    for name, actual in energy_errors(problem, metrics).items():
        if metrics[name] != actual:
            raise ValueError("Inconsistent energy evidence.")
    refined = metrics["refined_internal_energy"]
    if (
        refined <= 0
        or abs(metrics["validation_internal_energy"] - refined) / refined
        != metrics["validation_refinement_energy_gap"]
    ):
        raise ValueError("Inconsistent validation energy gap.")
    checks = field_checks(problem, metrics)
    if not all(row["accepted"] for row in checks.values()):
        raise ValueError("Failed finite-domain physics metrics.")
    details = meta["stress_intensity"]
    rows = details["reports"]
    tips = _rebuild_tips(problem, details)
    if not (
        len(tips) == len(rows)
        and set(tips) == set(problem.active_tip_ids)
        and all(r.status == "accepted" for r in tips.values())
        and metrics["maximum_stress_intensity_path_variation"]
        == max(r.path_variation for r in tips.values())
    ):
        raise ValueError("Missing or inconsistent per-tip evidence.")
    reference = problem.metadata.get("reference")
    if reference is not None:
        comparison = PublishedSIFReference2D.from_summary(reference).compare(
            SimpleNamespace(reports=tuple(tips.values()), report=tips.__getitem__),
            scale=problem.metadata["reference_scale"],
        )
        comparison["solver_quality_checks"] = checks

        # Manifest object keys may be sorted independently of tip arrays.
        # Compare the complete rows by identity, never by insertion order.
        def canonical(report):
            ordered = dict(report, tips=sorted(report["tips"], key=lambda row: row["tip_id"]))
            return json.dumps(ordered, sort_keys=True, allow_nan=False)

        if comparison["status"] != "accepted" or canonical(comparison) != canonical(
            meta["published_benchmark"]
        ):
            raise ValueError("Inconsistent published comparison or tip ordering.")
    elif meta.get("published_benchmark") is not None:
        raise ValueError("Missing scientific reference.")
    return checks


def review_finite_domain(manifest, *, expected_seal):
    """Verify integrity and apply today's scientific checks to saved observations.

    Recomputes quantities and per-tip reductions, not the underlying neural
    solution. A pass does not authorize a model or enable crack growth.
    """
    path = Path(manifest).resolve()
    raw = path.read_bytes()
    record = json.loads(raw)
    seal = provenance.verify_manifest(path)
    if (
        not seal.verified
        or seal.seal_id != expected_seal
        or raw != path.read_bytes()
        or record["provenance_seal"]["seal_id"] != expected_seal
    ):
        raise ValueError("Require the independently pinned finite-domain seal.")
    if not (
        record["schema"] == "agentfem.simulation-result"
        and record["status"] == "completed"
        and record["trust_level"] == "verified"
        and record["verification"]["acceptable"] is True
        and record["metadata"]["method"] == "finite_domain_xdem_d"
    ):
        raise ValueError("Source is not a verified finite-domain field.")
    return _check_finite_domain_record(record)
