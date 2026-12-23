# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Exercise the example's acceptance branch with a known exact oracle only."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from agentfem import learning, results

ROOT = Path(__file__).resolve().parents[1] / "examples" / "gino_geometry_operator"

pytestmark = pytest.mark.skipif(
    not hasattr(learning, "ModelReleases"), reason="Needs the paired field release core"
)


@pytest.fixture
def heat(monkeypatch):
    def load(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    return load("review_protocol"), load("review")


def test_trace_coordinates_and_ood_must_be_checked(heat):
    p, r = heat
    x = p.inputs(["0.81754", "1.1"])
    assert p.domain(x)
    assert p.domain(p.inputs(["0.75", "1.25"]))
    assert not p.domain(p.inputs(["0.75", "1.251"]))
    assert p.exact(x)[p.FIELD].shape == (2, 1, 49)
    packed = {
        "fields": {"heat_source": x["heat_source"]},
        "parameters": {"plate_width": x["plate_width"]},
        "input_geometry": x["source_points"].swapaxes(1, 2),
        "output_queries": x["response_points"].swapaxes(1, 2),
    }
    assert r._packed_domain(packed)
    packed["output_queries"][:, 0, 0] += 1e-7
    assert not r._packed_domain(packed)
    with pytest.raises(ValueError, match="coordinates"):
        p.exact(x)


def test_oracle_service_uses_one_reference_and_replay_cannot_activate(heat, tmp_path):
    p, r = heat
    sig = p.problem()
    exact = sig.bind(p.exact, signature=sig, revision="test-only:exact")
    poor = sig.bind(
        lambda q: {p.FIELD: np.zeros((len(q["plate_width"]), 1, 49))},
        signature=sig,
        revision="test-only:zero",
    )
    # Neither candidate is a trained model.
    report = p.review({"oracle": exact, "null": poor})
    assert report["accepted"] and report["selection"]["selected"] == "oracle"
    result = results.SimulationResult("oracle")
    assert r.serve(tmp_path, result, exact, report) == [
        "direct",
        "direct",
        "reference",
        "deferred",
    ]
    assert len(result.metadata["service"]) == 4
    parts = p.groups()
    planned = p.inputs(parts["validation"] + parts["calibration"] + parts["test"])
    submission = exact.submit(planned)
    replay = sig.bind_submission(submission, expected_fingerprint=submission.fingerprint)
    archived = p.review({"oracle": replay})
    assert archived["accepted"]
    journal = learning.ModelReleases.create(
        tmp_path / "review.sqlite", project="archive", policy_id="v1"
    )
    with pytest.raises(ValueError, match="not a deployable model"):
        journal.activate_fields(archived, expected_evaluation=archived["evaluation_id"])
    assert journal.summary()["active"] is None
