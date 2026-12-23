# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Failures of the prospective plate audit, using no deployment code or FEM."""

import runpy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def review(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "examples/structural_transfer"
    monkeypatch.syspath_prepend(str(folder))
    return runpy.run_path(str(folder / "plate_risk_audit.py"))


@pytest.mark.parametrize(
    ("medium", "fine", "expected"),
    [
        (3.9, None, "above"),
        (3.4, None, "below"),
        (3.63, 3.58, "changed_side"),
        (3.44, 3.55, "unresolved"),
        (3.6, 3.6, "unresolved"),
        (3.42, 3.44, "below"),
        (3.78, 3.76, "above"),
    ],
)
def test_refinements_and_censoring(review, medium, fine, expected):
    assert review["resolved"](medium * 1e6, None if fine is None else fine * 1e6) == expected


@pytest.mark.parametrize(
    ("first", "second"),
    [(3.42e6, None), (3.78e6, None), (4e6, 4.02e6), (np.nan, None), (3.6e6, np.inf)],
)
def test_missing_or_unplanned_fem(review, first, second):
    with pytest.raises(ValueError):
        review["resolved"](first, second)


def fields(v):
    return {"u": np.ones((2, 192)) * 1e-4, "vm": np.full((1, 192), v * 1e6)}


def test_side_failure_separate_from_field_failure(review):
    compare = review["compare"]
    actual = fields(3.59)
    score, side, ok = compare(fields(3.61), actual, "below")
    assert score < 1 and not side and not ok
    score, side, ok = compare(fields(3.1), actual, "below")
    assert score > 1 and side and not ok
    for why in ("changed_side", "unresolved"):
        assert compare(actual, actual, why) == (0.0, None, None)
    assert compare(actual, actual, "below") == (0.0, True, True)


def test_invalid_probe_shape_inputs_or_unexpected_status(review):
    for bad in (
        np.zeros((192, 1)),
        np.ones((2, 192)),
        np.ones((1, 192)) * np.nan,
        np.zeros((1, 192)),
        np.full((1, 192), -1.0),
    ):
        with pytest.raises(ValueError):
            review["checked_fields"]({**fields(3), "vm": bad})
    with pytest.raises(ValueError):
        review["compare"](fields(3), fields(3), "incorrect")


def test_fixed_draw_and_plan_identity(review):
    data = {"signature": {}, "status": "frozen", "plan_id": "other"}
    with pytest.raises(ValueError, match="calibration plan"):
        review["requests"]({}, data)


def test_reject_truncated_or_changed_block_before_campaign_read(review, tmp_path):
    path = tmp_path / "seal.json"
    path.write_text("{}")
    (tmp_path / "observed.json").write_text("{}")
    args = (tmp_path, 0, "plan", [])
    with pytest.raises(ValueError, match="Changed block"):
        review["block"](*args, review["sha"](path), "code")
    with pytest.raises(ValueError, match="Changed seal"):
        review["block"](*args, "other", "code")
