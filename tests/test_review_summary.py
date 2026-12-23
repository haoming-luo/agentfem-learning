# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A reviewer can preview a truthful rejection without disclosing a machine record."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from agentfem import provenance

# No policy exception is allowed to leave the reviewer process with project text.
OFFLINE = """
import runpy, sys

def block(event, args):
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise AssertionError("A network or subprocess was attempted")
    if event == "import" and args[0].split(".")[0] in {
        "torch", "neuralop", "mpi4py", "petsc4py", "dolfinx", "gmsh"
    }:
        raise AssertionError("Unexpected numerical backend")

sys.addaudithook(block)
runpy.run_module("agentfem_learning.review", run_name="__main__")
"""
PRIVATE = "do-not-copy-此处保密"


def call(tmp_path, *args, status):
    before = set(tmp_path.iterdir())
    proc = subprocess.run(
        [sys.executable, "-B", "-c", OFFLINE, *map(str, args)],
        cwd=tmp_path,
        env={**os.environ, "AGENTFEM_TELEMETRY": "off"},
        capture_output=True,
        text=True,
        check=False,
        timeout=35,
    )
    assert set(tmp_path.iterdir()) == before
    assert proc.returncode == status, (proc.stdout, proc.stderr)
    output = proc.stdout + proc.stderr
    assert PRIVATE not in output and "do-not-copy" not in output
    assert str(tmp_path) not in output and "sha256:" not in output
    if status == 2:
        assert not proc.stdout
        payload = json.loads(proc.stderr)
        assert set(payload) == {"schema", "code"}
        assert payload["schema"] == "agentfem.review-error.v1"
        return payload["code"]
    assert not proc.stderr
    return json.loads(proc.stdout)


def paired():
    if not hasattr(provenance, "read_verified_manifest"):
        pytest.skip("requires paired core")
    from agentfem import learning

    if not hasattr(learning, "field_review_summary"):
        pytest.skip("requires paired review core")
    return learning


def example(folder, *, fail, field="field_evaluation", completed=True):
    learning = paired()
    from agentfem import results

    signature = learning.FieldSignature(
        inputs=(learning.FieldEncoding("a", "input", "1", shape=()),),
        outputs=(learning.FieldEncoding(PRIVATE, "output", "K", shape=(2,)),),
        layout=PRIVATE,
        output_bounds={PRIVATE: (0, None)},
    )

    def predict(q):
        a = q["a"]
        return {PRIVATE: np.column_stack((a, a))}

    def reference(ids, scale=1.0):
        x = {"a": np.array(ids, dtype=float)}
        return ids, x, {PRIVATE: predict(x)[PRIVATE] * scale}

    def test(ids):
        return reference(ids, 1.5 if fail else 1.0)

    parts = {
        "training": ("1",),
        "validation": ("2", "3"),
        "calibration": ("4", "5", "6", "7"),
        "test": ("8", "9"),
    }
    m = signature.bind(predict, revision=PRIVATE, signature=signature)
    data = m.submit({"a": np.arange(2, 10, dtype=float)})
    model = signature.bind_submission(data, expected_fingerprint=data.fingerprint)
    params = {
        "models": {PRIVATE: model},
        "training_ids": parts["training"],
        "validation": reference(parts["validation"]),
        "calibration_ids": parts["calibration"],
        "test_ids": parts["test"],
        "partition_inputs": {name: reference(ids)[1] for name, ids in parts.items()},
        "limits": {PRIVATE: {"worst_l2": 0.05}},
        "objective": (PRIVATE, "worst_l2"),
        "coverage": 0.8,
        "load_calibration": reference,
    }
    frozen = learning.evaluate_fields(**params)
    report = learning.evaluate_fields(**params, expected_plan=frozen["plan_id"], load_test=test)
    result = results.SimulationResult(PRIVATE, metadata={field: report, "remarks": PRIVATE})
    if not completed:
        result.status = "failed"
    path = result.write_manifest(folder / (PRIVATE + ".json"))
    return (
        path,
        "--seal",
        provenance.verify_manifest(path).seal_id,
        "--evaluation",
        report["evaluation_id"],
    )


@pytest.mark.parametrize("fail", [True, False])
def test_offline_pinned_report(tmp_path, fail):
    args = example(tmp_path, fail=fail, field=PRIVATE)
    report = call(tmp_path, *args, "--entry", PRIVATE, status=3 if fail else 0)
    assert report["scope"] == "submitted_answers_only"
    assert report["status"] == ("test_failed" if fail else "passed")
    assert report["test_groups"] == 2
    assert report["outside_limits"] == (2 if fail else 0)
    assert report["observed_coverage"] == (0.0 if fail else 1.0)


def test_refuses_changed_missing_or_unconfirmed_data(tmp_path):
    args = example(tmp_path, fail=False)
    assert call(tmp_path, *args[:-1], PRIVATE, status=2) == "unconfirmed_review"
    assert call(tmp_path, *args, "--entry", PRIVATE, status=2) == "unconfirmed_review"
    assert call(tmp_path, *args, "--" + PRIVATE, status=2) == "invalid_arguments"
    assert call(tmp_path, *args[:2], PRIVATE, *args[3:], status=2) == "unverified_result"
    args[0].write_text(PRIVATE)
    assert call(tmp_path, *args, status=2) == "unverified_result"


def test_incomplete_simulation_is_not_shareable(tmp_path):
    args = example(tmp_path, fail=False, completed=False)
    assert call(tmp_path, *args, status=2) == "incomplete_result"


def test_old_core_refuses_without_loading_a_backend(tmp_path, monkeypatch, capsys):
    if hasattr(provenance, "read_verified_manifest"):
        import agentfem_learning.review as preview

        monkeypatch.delattr(provenance, "read_verified_manifest")
        assert preview.main([PRIVATE, "--seal", PRIVATE, "--evaluation", PRIVATE]) == 2
        out = capsys.readouterr()
        assert out.out == "" and json.loads(out.err)["code"] == "feature_missing"
        return
    args = (PRIVATE, "--seal", PRIVATE, "--evaluation", PRIVATE)
    assert call(tmp_path, *args, status=2) == "feature_missing"
