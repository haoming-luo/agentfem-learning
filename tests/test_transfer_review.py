# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the example reviewer's boundaries, without importing the producer."""

import io
import runpy
from pathlib import Path

import numpy as np
import pytest

review = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/checked_starts/audit_transfer.py")
)


def mapping():
    return {
        "kind": "nonmatching_affine_nodal",
        "scope": "interpolation_points_only",
        "partition_specific": True,
        "checked_points": 12960,
        "target_layout": "sha256:hole",
        "source_layout": "sha256:intact",
        "reference_tolerance": 1e-12,
        "max_reference_violation": 1e-14,
    }


def test_coverage_distinguishes_regions_and_origins():
    check = review["check_mapping"]
    check(mapping(), "neural", "hole", "sha256:intact", "sha256:hole")
    check(None, "previous", "hole", "sha256:intact", "sha256:hole")
    for arm, target in [("previous", "hole"), ("coarse", "hole"), ("neural", "remesh")]:
        with pytest.raises(ValueError):
            check(mapping(), arm, target, "sha256:intact", "sha256:hole")
    for bad in (
        None,
        dict(mapping(), max_reference_violation=2e-12),
        dict(mapping(), source_layout="sha256:hole"),
        dict(mapping(), checked_points=0),
    ):
        with pytest.raises(ValueError):
            check(bad, "neural", "hole", "sha256:intact", "sha256:hole")


@pytest.mark.parametrize("stage", review["SETUP"] + review["TIMES"])
def test_stages_cannot_be_subtracted_from_online_cost(stage):
    row = dict.fromkeys(review["TIMES"], 0.2)
    block = dict.fromkeys(review["SETUP"], 0.1)
    block.update(cases=[row], online_seconds=1.1)
    assert review["charge"](block)[0] == pytest.approx(1.1)
    (row if stage in row else block)[stage] = 0.0
    with pytest.raises(ValueError, match="Accounting"):
        review["charge"](block)


def test_resultant_and_field_gate_independent_of_seed_quality():
    base = {"support": [0.0, 2.0], "norm": 1.0}
    row = {
        "support": [0.0, 2.0],
        "difference_norm": 1.0e-9,
        "field_error": 1.0e-9,
        "reaction_error": 0.0,
        "seed_error": 20.0,
    }
    review["quality"](row, base, 2)
    for change in (
        {"support": [0.0, -2.0]},
        {"field_error": 0.0},
        {"field_error": 2e-6, "difference_norm": 2e-6},
        {"seed_error": True},
    ):
        with pytest.raises(ValueError):
            review["quality"]({**row, **change}, base, 2)


def test_offline_reviewer_rejects_unexpected_archive():
    archive = io.BytesIO()
    np.savez(archive, mean=np.zeros(1089), extra=np.arange(3))
    with pytest.raises(ValueError, match="inventory"):
        review["arrays_for"](archive.getvalue(), 1)


def test_pure_numpy_replay_respects_source_bounds_and_decodes_batch():
    payload = {
        "mean": np.array([[5.0, 6.0, 7.0]]),
        "basis": np.array([[1.0, 2.0, 3.0]]),
        "x_scale": np.ones(1),
        "x_mean": np.zeros(1),
        "y_scale": np.full(1, 2.0),
        "y_mean": np.zeros(1),
    }
    for layer in ("0", "2", "4"):
        payload[layer + ".weight"] = np.ones((1, 1), dtype=np.float32)
        payload[layer + ".bias"] = np.zeros(1, dtype=np.float32)
    x = np.array([0.8, 0.2, 0.5])
    expected = (
        payload["mean"]
        + 2 * np.tanh(np.tanh((x[:, None, None] - 0.2) / 0.6)) * payload["basis"]
    )
    np.testing.assert_allclose(review["replay_neural"](x, payload), expected, rtol=1e-6)
    for bad in (x + 1, [np.nan], [0.1], [True], np.ma.array(x), np.atleast_2d(x)):
        with pytest.raises(ValueError, match="positions"):
            review["replay_neural"](bad, payload)
