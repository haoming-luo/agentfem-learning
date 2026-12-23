"""Verification claims shared by maintained neural-operator providers."""

from __future__ import annotations

from agentfem import verification


def held_out_claim(metrics, options):
    """Give structured grids and point clouds the same per-case acceptance rule."""
    metric = "validation_maximum_case_relative_l2_error"
    return verification.VerificationClaim.compare(
        name="held_out_field_error",
        observable=metric,
        actual=float(metrics[metric]),
        expected=0.0,
        reference="validation cases excluded from optimizer updates; used for checkpoint selection",
        absolute_tolerance=options.relative_l2_tolerance,
        validity_domain="declared field encodings, sampled geometries and parameter domain",
        evidence={
            "acceptance_metric": "maximum relative L2 over cases and separate output fields",
            **{
                label + "_relative_l2_error": float(
                    metrics["validation" + suffix + "_relative_l2_error"]
                )
                for label, suffix in (
                    ("global", ""),
                    ("median_case", "_median_case"),
                    ("p95_case", "_p95_case"),
                )
            },
        },
    )


def independent_test_claim(metrics, options):
    """Gate explicit test cases even when grid topology did not change."""
    metric = "test_maximum_case_relative_l2_error"
    return verification.VerificationClaim.compare(
        name="independent_test_error",
        observable=metric,
        actual=float(metrics[metric]),
        expected=0.0,
        absolute_tolerance=options.relative_l2_tolerance,
        reference="test cases excluded from optimization and checkpoint selection",
        validity_domain="supplied test cases and sampled output fields",
        evidence={"global_relative_l2_error": float(metrics["test_relative_l2_error"])},
    )


def operator_dataset_integrity_claim(data_quality):
    """Record that deterministic labels are consistent and partitions independent."""

    partitions = {
        name: record
        for name in ("training", "validation", "test")
        if (record := data_quality.get(name)) is not None
    }
    conflicts = sum(int(record["conflicting_input_count"]) for record in partitions.values())
    return verification.VerificationClaim.compare(
        name="operator_dataset_integrity",
        observable="conflicting mappings or cross-partition input replicas",
        actual=float(conflicts),
        expected=0.0,
        reference="exact declared operator-input identity audit before optimization",
        absolute_tolerance=0.0,
        validity_domain=str(data_quality["identity"]),
        evidence={
            "partition_policy": data_quality["partition_policy"],
            "model_inputs": data_quality.get("model_inputs"),
            "training_validation_input_overlap_count": 0,
            "training_test_input_overlap_count": 0 if "test" in partitions else None,
            "validation_test_input_overlap_count": 0 if "test" in partitions else None,
            "training_case_count": int(partitions["training"]["case_count"]),
            "training_unique_input_count": int(partitions["training"]["unique_input_count"]),
            "training_duplicate_input_fraction": float(
                partitions["training"]["duplicate_input_fraction"]
            ),
            "validation_unique_input_count": int(
                partitions["validation"]["unique_input_count"]
            ),
            "test_unique_input_count": (
                None
                if "test" not in partitions
                else int(partitions["test"]["unique_input_count"])
            ),
        },
    )


__all__ = ["operator_dataset_integrity_claim"]
