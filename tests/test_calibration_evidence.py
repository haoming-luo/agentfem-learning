# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from agentfem_learning.learned_constitutive import evaluate_calibration_evidence


def _record():
    return {
        "schema": "agentfem-learning.constitutive-calibration-evidence.v1",
        "status": "accepted",
        "calibration_scope": "Alloy X, room temperature, small-strain cyclic loading.",
        "source": {
            "kind": "published_experiment",
            "identifier": "https://example.org/stable-record",
            "license": "CC-BY-4.0",
            "raw_data_sha256": "a" * 64,
        },
        "model": {
            "architecture": "example.v1",
            "revision": "immutable-revision",
            "weights_sha256": "b" * 64,
        },
        "calibration_objective": {
            "name": "weighted_stress_history_fit",
            "loss": "mean squared Cauchy-stress error",
            "weighting": "equal trajectory weight",
        },
        "partitions": {
            "fit": ["fit-1"],
            "validation": ["validation-1"],
            "held_out": ["blind-1"],
        },
        "units": {"strain": "1", "stress": "Pa"},
        "held_out_metrics": [
            {
                "name": "stress_rmse_pa",
                "value": 2.0e6,
                "maximum": 5.0e6,
                "unit": "Pa",
                "sample_count": 12,
            }
        ],
    }


def test_calibration_evidence_accepts_independent_held_out_contract():
    assert evaluate_calibration_evidence(_record()).accepted


def test_calibration_evidence_rejects_leakage_and_placeholder_status():
    leaked = _record()
    leaked["partitions"]["held_out"] = ["fit-1"]
    assert not evaluate_calibration_evidence(leaked).accepted
    placeholder = deepcopy(_record())
    placeholder["status"] = "not_established"
    assert not evaluate_calibration_evidence(placeholder).accepted


@pytest.mark.parametrize(
    "section,key,bad",
    [
        ("source", "kind", []),
        ("source", "license", "REPLACE_WITH_REUSE_TERMS"),
        ("calibration_objective", "name", "REPLACE_WITH_OBJECTIVE_NAME"),
        ("model", "revision", "HEAD"),
        ("model", "revision", "main"),
        ("partitions", "held_out", ["fit-1 "]),
        ("units", "stress", " "),
        ("metric", "value", True),
        ("metric", "value", -1),
        ("metric", "value", 10**400),
        ("metric", "sample_count", True),
        ("metric", "maximum", float("inf")),
        ("metric", "maximum", True),
    ],
)
def test_incomplete_or_malformed_evidence_cannot_promote(section, key, bad):
    record = _record()
    record["held_out_metrics"][0]["value"] = 0
    item = record["held_out_metrics"][0] if section == "metric" else record[section]
    item[key] = bad
    assert not evaluate_calibration_evidence(record).accepted


def test_not_a_record():
    assert not evaluate_calibration_evidence(None).accepted
