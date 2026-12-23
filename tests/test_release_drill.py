# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Archive-only review uses core and NumPy, no live ledger or training package."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from agentfem import learning

HERE = Path(__file__).resolve().parents[1] / "examples" / "model_releases"
GUARD = """
import runpy,sys
class NoRuntime:
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {
            'torch','neuralop','dolfinx','mpi4py','petsc4py','agentfem_learning'
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0,NoRuntime())
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""


@pytest.fixture
def invoke(tmp_path):
    def invoke(*args):
        return subprocess.run(
            [sys.executable, "-B", *args],
            cwd=tmp_path,
            check=False,
            text=True,
            capture_output=True,
            timeout=40,
            env={**os.environ, "AGENTFEM_TELEMETRY": "off"},
        )

    return invoke


def test_archive_replay_requires_only_result_and_external_pins(tmp_path, invoke):
    output = invoke(str(HERE / "run.py"), "live")
    if not hasattr(learning, "ModelReleases"):
        assert output.returncode and "feature_missing:" in output.stderr
        assert not (tmp_path / "live").exists()
        pytest.skip("Requires paired core; legacy refusal tested")
    assert output.returncode == 0, output.stderr
    pins = json.loads(output.stdout)
    source = tmp_path / "live" / "result.json"
    dest = tmp_path / "snapshot.json"
    shutil.copyfile(source, dest)
    script = tmp_path / "inspect_release.py"
    shutil.copyfile(HERE / "replay.py", script)
    args = ["-c", GUARD, script.name, dest.name, "--head", pins["head"], "--seal"]
    out = invoke(*args, pins["seal"])
    assert out.returncode == 0, out.stderr
    records = json.loads(out.stdout)
    assert [row["now_withdrawn"] for row in records] == [False, True, False]
    assert len({row["head"] for row in records}) == 3
    assert len({row["model_id"] for row in records}) == 2
    assert all(0 < row["relative_l2"] <= 0.002 for row in records)
    assert records[0]["end_K"] == records[2]["end_K"]
    assert invoke(*args, pins["head"]).returncode != 0
    edited = json.loads(source.read_bytes())
    edited["metadata"]["answers"][1]["rise_K"][0] = 1.0
    dest.write_text(json.dumps(edited), encoding="utf-8")
    assert invoke(*args, pins["seal"]).returncode != 0
    assert invoke(str(HERE / "run.py"), "live").returncode != 0


@pytest.mark.parametrize("fem", [False, True])
def test_operating_counts_and_fields_are_separate_from_test_counts(tmp_path, invoke, fem):
    import numpy as np

    args = []
    if fem:
        if os.environ.get("AGENTFEM_TEST_FIELD_REFERENCE") != "1":
            pytest.skip(
                "Opt in with AGENTFEM_TEST_FIELD_REFERENCE=1 for the DOLFINx/VTU example"
            )
        args = ["--view", "--fem"]
    out = invoke(HERE / "field_run.py", "cohort", *args)
    if not hasattr(learning, "field_run_summary"):
        assert out.returncode and "feature_missing:" in out.stderr
        assert not (tmp_path / "cohort").exists()
        pytest.skip("Requires paired core; legacy refusal tested")
    assert out.returncode == 0, out.stderr
    pins = json.loads(out.stdout)
    saved = tmp_path / "cohort" / "result.json"
    record = json.loads(saved.read_bytes())
    assert len(record["history_records"]) == 4
    data = record["metadata"]
    histories = {r["name"]: r for r in record["history_records"]}
    assert len(data["rod_cases"]) == 5 and len(histories) == 4
    for request, case in data["rod_cases"].items():
        answer = case["answer"]
        a = case["a"]
        assert request in data["field_run"]["requests"]
        if a == 0.5713:
            assert answer is None
            continue
        curve = histories[answer]
        x = np.asarray(curve["abscissa"])
        np.testing.assert_array_equal(x, np.linspace(0, 1, 65))
        expected = 10 * np.log1p(a * x) / a
        # Additional test-only check, not reported as an operational decision.
        tolerance = 0.002 if answer.startswith("direct") else 2e-6
        assert np.linalg.norm(curve["values"] - expected) / np.linalg.norm(expected) < tolerance
    shutil.copyfile(saved, tmp_path / "result.json")
    if fem:
        import pyvista as pv

        copied = shutil.copyfile(saved.with_name("probes.vtu"), tmp_path / "probes.vtu")
        grid = pv.read(copied)
        assert grid.n_points == 65 and set(grid.point_data) == set(histories)
        for name in histories:
            np.testing.assert_array_equal(grid.point_data[name], histories[name]["values"])
    # A new Python process sees only the result, pinned ID and (optional) VTU.
    script = tmp_path / "read.py"
    script.write_text(
        "import json, sys\n"
        "from agentfem import learning, provenance\n"
        "record = provenance.read_verified_manifest('result.json', expected_seal=sys.argv[1])\n"
        "print(json.dumps(learning.field_run_summary(record['metadata']['field_run'], "
        "expected_run=sys.argv[2])))\n",
        encoding="utf-8",
    )
    cmd = ["-c", GUARD, script.name, pins["seal"]]
    replay = invoke(*cmd, pins["run"])
    assert replay.returncode == 0, replay.stderr
    summary = json.loads(replay.stdout)
    assert summary["counts"] == {"direct": 3, "reference": 1, "deferred": 1, "failed": 0}
    assert summary["unresolved"] == 1 and summary["planned"] == 5
    assert summary["reference_calls"] == summary["call_limit"] == 1
    assert summary["evaluation"]["test_groups"] == 24
    assert summary["direct_checks"] == {
        "resolved": 2,
        "misses": 0,
        "unreviewed": 1,
        "inconclusive": 0,
    }
    assert invoke(*cmd, pins["seal"]).returncode != 0
    assert invoke(HERE / "field_run.py", "cohort", *args).returncode != 0
