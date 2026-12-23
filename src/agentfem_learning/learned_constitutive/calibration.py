# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed evidence contract for learned-material calibration."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class CalibrationCheck:
    name: str
    accepted: bool
    observed: object
    expected: object

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "accepted": self.accepted,
            "observed": self.observed,
            "expected": self.expected,
        }


@dataclass(frozen=True)
class CalibrationEvidenceReport:
    checks: tuple[CalibrationCheck, ...]

    @property
    def accepted(self) -> bool:
        return bool(self.checks) and all(check.accepted for check in self.checks)

    def summary(self) -> dict[str, object]:
        return {
            "schema": "agentfem-learning.calibration-evidence-report.v1",
            "accepted": self.accepted,
            "checks": [check.summary() for check in self.checks],
        }


def _check(name: str, accepted: bool, observed: object, expected: object):
    return CalibrationCheck(name, bool(accepted), observed, expected)


def _declared(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value == value.strip()
        and not value.casefold().startswith(("replace_with_", "replace with "))
    )


def _error(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def evaluate_calibration_evidence(
    record: Mapping[str, object],
) -> CalibrationEvidenceReport:
    """Validate provenance, split independence and declared held-out metrics.

    This checks the evidence contract, not the truth of an external paper or
    experiment. Raw-data authentication and reproduction remain mandatory
    scientific work outside this structural validator.
    """

    if not isinstance(record, Mapping):
        return CalibrationEvidenceReport((_check("record", False, type(record).__name__, "mapping"),))
    source = record.get("source", {})
    model = record.get("model", {})
    partitions = record.get("partitions", {})
    metrics = record.get("held_out_metrics", ())
    objective = record.get("calibration_objective", {})
    checks = [
        _check(
            "schema",
            record.get("schema")
            == "agentfem-learning.constitutive-calibration-evidence.v1",
            record.get("schema"),
            "agentfem-learning.constitutive-calibration-evidence.v1",
        ),
        _check("status", record.get("status") == "accepted", record.get("status"), "accepted"),
        _check(
            "scope",
            _declared(record.get("calibration_scope")),
            record.get("calibration_scope"),
            "nonempty explicit scope",
        ),
    ]
    source_mapping = source if isinstance(source, Mapping) else {}
    model_mapping = model if isinstance(model, Mapping) else {}
    checks.extend(
        (
            _check(
                "source.kind",
                source_mapping.get("kind") in ("experiment", "published_experiment"),
                source_mapping.get("kind"),
                ["experiment", "published_experiment"],
            ),
            _check(
                "source.identifier",
                _declared(source_mapping.get("identifier")),
                source_mapping.get("identifier"),
                "DOI, repository record, or stable publication URL",
            ),
            _check(
                "source.license",
                _declared(source_mapping.get("license")),
                source_mapping.get("license"),
                "declared reuse terms",
            ),
            _check(
                "source.raw_data_sha256",
                isinstance(source_mapping.get("raw_data_sha256"), str)
                and bool(_SHA256.fullmatch(source_mapping["raw_data_sha256"])),
                source_mapping.get("raw_data_sha256"),
                "64 lowercase hexadecimal characters",
            ),
            _check(
                "model.identity",
                all(
                    _declared(model_mapping.get(name))
                    for name in ("architecture", "revision", "weights_sha256")
                )
                and model_mapping["revision"].casefold() not in ("head", "main", "master", "latest")
                and bool(_SHA256.fullmatch(model_mapping["weights_sha256"])),
                dict(model_mapping),
                "architecture, immutable revision, and weights SHA-256",
            ),
        )
    )
    checks.append(
        _check(
            "calibration_objective",
            isinstance(objective, Mapping)
            and all(
                _declared(objective.get(name))
                for name in ("name", "loss", "weighting")
            ),
            dict(objective) if isinstance(objective, Mapping) else objective,
            "named objective, loss, and weighting policy",
        )
    )

    partition_mapping = partitions if isinstance(partitions, Mapping) else {}
    sets = {}
    for name in ("fit", "validation", "held_out"):
        values = partition_mapping.get(name, ())
        valid = (
            isinstance(values, list)
            and bool(values)
            and all(_declared(value) for value in values)
            and len(values) == len(set(values))
        )
        sets[name] = set(values) if valid else set()
        checks.append(
            _check(f"partitions.{name}", valid, values, "nonempty unique sample IDs")
        )
    overlap = (sets["fit"] & sets["validation"]) | (
        sets["fit"] & sets["held_out"]
    ) | (sets["validation"] & sets["held_out"])
    checks.append(_check("partitions.disjoint", not overlap, sorted(overlap), []))

    units = record.get("units", {})
    checks.append(
        _check(
            "units",
            isinstance(units, Mapping)
            and bool(units)
            and all(_declared(key) and _declared(value) for key, value in units.items()),
            dict(units) if isinstance(units, Mapping) else units,
            "nonempty quantity-to-unit mapping",
        )
    )
    valid_metrics = isinstance(metrics, list) and bool(metrics)
    if valid_metrics:
        for index, metric in enumerate(metrics):
            if not isinstance(metric, Mapping):
                checks.append(_check(f"metric.{index}", False, metric, "metric mapping"))
                continue
            value = metric.get("value")
            maximum = metric.get("maximum")
            name = metric.get("name")
            unit = metric.get("unit")
            sample_count = metric.get("sample_count")
            checks.append(
                _check(
                    f"metric.{index}.{metric.get('name', 'unnamed')}",
                    _declared(name)
                    and _declared(unit)
                    and isinstance(sample_count, int)
                    and not isinstance(sample_count, bool)
                    and sample_count > 0
                    and _error(value)
                    and _error(maximum)
                    and value <= maximum,
                    value,
                    {
                        "maximum": maximum,
                        "minimum": 0,
                        "partition": "held_out",
                        "unit": unit,
                        "minimum_sample_count": 1,
                    },
                )
            )
    else:
        checks.append(_check("held_out_metrics", False, metrics, "nonempty metric list"))
    return CalibrationEvidenceReport(tuple(checks))


__all__ = [
    "CalibrationCheck",
    "CalibrationEvidenceReport",
    "evaluate_calibration_evidence",
]
