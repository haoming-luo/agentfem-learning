# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline checks of numerical evidence; do not import FEM or the timed producer."""

import runpy
from pathlib import Path

import pytest

review = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/checked_starts/audit.py")
)


def observation():
    template = {
        "initial_guess": "provided",
        "initial_residual": 30.0,
        "converged_reason": 2,
        "iterations": 13,
        "ksp_residual": 1e-12,
        "final_residual": 1e-6,
        "accepted": False,
    }
    return {
        "source": "coarse",
        "accepted": True,
        "rhs_norm": 1.0,
        "threshold": 1e-9,
        "total_iterations": 24,
        "attempts": [
            template,
            {
                **template,
                "initial_guess": "zero_free",
                "initial_residual": 1.0,
                "final_residual": 1e-12,
                "iterations": 11,
                "accepted": True,
            },
        ],
    }


def test_true_residual_rejected_seed_costs_two_attempts():
    assert review["check_solve"](observation(), "coarse") == (24, 1)


@pytest.mark.parametrize(
    "change",
    ["nan", "stopping", "reason", "accounting", "retry", "residual", "seed", "boolean"],
)
def test_offline_review_catches_false_success(change):
    record = observation()
    last = record["attempts"][-1]
    if change == "nan":
        last["final_residual"] = float("nan")
    if change == "stopping":
        record["threshold"] = 1e-6
    if change == "reason":
        last["converged_reason"] = -1
    if change == "accounting":
        record["total_iterations"] = 11
    if change == "retry":
        last["initial_guess"] = "provided"
    if change == "residual":
        last["final_residual"] = 1e-8
    if change == "seed":
        record["attempts"][0]["accepted"] = True
    if change == "boolean":
        last["iterations"] = True
    with pytest.raises(ValueError):
        review["check_solve"](record, "coarse")
