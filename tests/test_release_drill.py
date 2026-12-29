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


@pytest.mark.skipif(
    os.environ.get("AGENTFEM_TEST_FIELD_REFERENCE") != "1",
    reason="requires installed FEM runtime",
)
def test_active_rod_spends_only_approved_budget(tmp_path, invoke):
    output = invoke(HERE / "active.py", "active")
    assert output.returncode == 0, output.stderr
    summary = json.loads(output.stdout)
    assert summary["counts"] == {"direct": 3, "reference": 1, "deferred": 1, "failed": 0}
    assert summary["evaluation"]["test_groups"] == 200
    assert summary["cost"]["status"] == "incomplete"
    cmd = [
        "-m",
        "agentfem_learning.review",
        "active/result.json",
        "--seal",
        summary["seal"],
        "--run",
    ]
    preview = invoke(*cmd, summary["run_id"])
    assert preview.returncode == 3, preview.stderr
    assert "sha256:" not in preview.stdout
    assert json.loads(preview.stdout)["status"] == "needs_review"
    assert invoke(*cmd, summary["model_id"]).returncode == 2
    assert summary["direct_checks"]["resolved"] == 3
    assert summary["direct_checks"]["misses"] == 0
    metadata = json.loads((tmp_path / "active/result.json").read_text())["metadata"]
    assert metadata["acquisition"]["spent"] == 4
    assert len(metadata["acquisition"]["observed_ids"]) == 5
    assert summary["reference_calls"] == summary["call_limit"] == 1
    assert invoke(HERE / "active.py", "active").returncode != 0
    args = [
        HERE / "deferred.py",
        "active",
        "--seal",
        summary["seal"],
        "--run",
        summary["run_id"],
    ]
    prepared = invoke(*args, "prepare")
    assert prepared.returncode == 0, prepared.stderr
    controller = json.loads(prepared.stdout)
    assert controller["remaining"] == 1
    args += ["--ledger", controller["ledger"]]
    assert invoke(*args, "recover").returncode != 0
    assert not (tmp_path / "active/local-worker").exists()
    launched = invoke(*args, "approve")
    assert launched.returncode == 0, launched.stderr
    receipt = json.loads(launched.stdout)
    assert receipt["remaining"] == 0
    assert json.loads(invoke(*args, "approve").stdout) == receipt
    checked = invoke(*args, "recover")
    assert checked.returncode == 0, checked.stderr
    recovered = json.loads(checked.stdout)
    assert recovered["run_id"] == receipt["run_id"] and recovered["accepted"]
    (tmp_path / "active/local-worker").rename(tmp_path / "disconnected")
    assert json.loads(invoke(*args, "inspect").stdout) == recovered
    with (tmp_path / "active/reference/rod.py").open("a") as stream:
        stream.write("\n# modified project\n")
    assert invoke(*args, "inspect").returncode != 0


@pytest.mark.skipif(
    os.environ.get("AGENTFEM_TEST_FIELD_REFERENCE") != "1",
    reason="requires installed FEM runtime",
)
def test_only_price_complete_pinned_cohorts(tmp_path, invoke):
    from agentfem import provenance

    from agentfem_learning.workbench import assess_field_cost

    output = invoke(HERE / "active.py", "measured", "--measure")
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout)
    preview = invoke(
        "-m",
        "agentfem_learning.review",
        "measured/result.json",
        "--seal",
        report["seal"],
        "--run",
        report["run_id"],
    )
    assert preview.returncode == 0, preview.stderr
    assert json.loads(preview.stdout)["status"] == "complete"
    metadata = provenance.read_verified_manifest(
        tmp_path / "measured/result.json", expected_seal=report["seal"]
    )["metadata"]
    run = metadata["field_run"]
    ids = run["requests"]
    assert report["cost"]["status"] in {"estimated", "no_saving"}
    assert report["reference_calls"] == 2
    online = 1 + metadata["online_with_checks_seconds"]
    options = {
        "expected_run": report["run_id"],
        "preparation_seconds": 6 * online,
        "online_seconds": online,
    }
    price = assess_field_cost(run, **options, reference_seconds=dict.fromkeys(ids, online))
    assert price["break_even_cohorts"] == 2
    price = assess_field_cost(run, **options, reference_seconds=dict.fromkeys(ids, online / 10))
    assert price["break_even_cohorts"] is None
    with pytest.raises(ValueError, match="baseline"):
        assess_field_cost(run, **options, reference_seconds=dict.fromkeys(ids[1:], online))
    with pytest.raises(ValueError, match="finite"):
        assess_field_cost(run, **options, reference_seconds=dict.fromkeys(ids, float("nan")))


@pytest.mark.skipif(
    os.environ.get("AGENTFEM_TEST_FIELD_REFERENCE") != "1",
    reason="requires installed FEM runtime",
)
def test_budgeted_multifidelity_and_timing_replay(tmp_path, invoke):
    from agentfem import provenance

    from agentfem_learning.workbench import audit_field_trials

    output = invoke(HERE / "multifidelity.py", "paired")
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout)
    assert (report["fine"], report["coarse"], report["rounds"]) == (9, 41, 2)
    root = tmp_path / "paired"
    meta = provenance.read_verified_manifest(
        root / "result.json", expected_seal=report["seal"]
    )["metadata"]
    assert meta["acquisition"]["remaining"] == 0
    assert meta["audit"]["cohort"]["evaluation"]["test_groups"] == 200
    runs, pins = [], []
    for i, seal in enumerate(meta["trials"], 1):
        run = provenance.read_verified_manifest(
            root / f"repeat-{i}" / "result.json", expected_seal=seal
        )["metadata"]["field_run"]
        runs.append(run)
        pins.append(run["run_id"])
    options = {"expected_runs": pins, "preparation_seconds": 10.0}
    timings = [(r, 100.0, dict.fromkeys(r["requests"], 40.0)) for r in runs]
    audit = audit_field_trials(timings, **options)
    assert audit["speedup"]["median"] == 2 and audit["break_even_cohorts"] == 1
    assert audit["cohort"]["direct_checks"]["resolved"] == 3
    timings[1] = (runs[1], 300.0, timings[1][2])
    mixed = audit_field_trials(timings, **options)
    assert mixed["status"] == "mixed" and mixed["break_even_cohorts"] is None
    with pytest.raises(ValueError, match="distinct"):
        audit_field_trials(timings, expected_runs=[pins[0]] * 3, preparation_seconds=1.0)
    with pytest.raises(ValueError, match="changed|Unexpected"):
        audit_field_trials(timings[::-1], **options)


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
