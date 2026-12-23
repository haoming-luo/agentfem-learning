# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Review sampled fields only; isolate files and imports even when FE is installed."""

import importlib.util
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "examples" / "independent_fields"
GUARD = """
import runpy,sys
class NoRuntime:
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {
            'torch','neuralop','dolfinx','mpi4py','petsc4py','agentfem_learning','skfem'
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0,NoRuntime())
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""


@pytest.fixture
def kit(tmp_path, monkeypatch):
    for name in ("question.py", "compare.py"):
        shutil.copyfile(SOURCE / name, tmp_path / name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "question", raising=False)
    try:
        try:
            api = runpy.run_path(str(tmp_path / "compare.py"))
        except SystemExit as exc:
            if "feature_missing:" not in str(exc):
                raise
            if os.environ.get("AGENTFEM_REQUIRE_SAMPLES") == "1":
                pytest.fail(str(exc))
            pytest.skip("Needs paired AgentFEM sampled-field API.")
        yield api
    finally:
        sys.modules.pop("question", None)


def tables(kit, directory, *, perturb=0.001):
    # Deliberately synthetic data; this is a protocol test, not evidence
    # of either solver's behavior.
    spec = kit["SPEC"]
    request = kit["inputs"](kit["PUBLIC"][::-1])
    target = kit["exact"](request)["rise"]
    receipts = {}
    for key, n in kit["EXPECTED"].items():
        receipts[key] = []
        for level in range(3 - n, 3):
            if key == "agentfem":
                origin, nx, ny = "agentfem:fixture:quad-q1", 12, 10
                y = target * (1 + perturb / 4**level)
            else:
                origin, nx, ny = "scikit-fem:fixture:tri-p1", 13, 11
                y = target * (1 - perturb / 4**level)
            source = f"{origin}:{nx << level}x{ny << level}:v1"
            if key == "swapped":
                y, source = y[:, ::-1], source + ":swapped"
            data = spec.submit_samples(request, {"rise": y}, revision=source)
            data.write(directory / key / str(level))
            receipts[key].append(data.fingerprint)
    return receipts


def test_reviewer_uses_data_only_even_for_negative_control(kit, tmp_path):
    receipts = tables(kit, tmp_path)
    flags = [arg for k, v in receipts.items() for arg in ("--" + k, *v)]

    def invoke(folder, *args):
        return subprocess.run(
            [sys.executable, "-B", "-c", GUARD, "compare.py", ".", folder, *flags, *args],
            cwd=tmp_path,
            check=False,
            capture_output=True,
            text=True,
            timeout=45,
            env={**os.environ, "AGENTFEM_TELEMETRY": "off"},
        )

    plan = invoke("plan")
    assert plan.returncode == 0, plan.stderr
    freeze = json.loads(plan.stdout)
    assert freeze["states"]["swapped"] == "no_candidate"
    assert invoke("forged", "--frozen", "plan", "--seal", "bad").returncode != 0
    assert not (tmp_path / "forged").exists()
    report = invoke("review", "--frozen", "plan", "--seal", freeze["seal"])
    assert report.returncode == 0, report.stderr
    record = kit["provenance"].read_verified_manifest(
        tmp_path / "review" / "result.json", expected_seal=json.loads(report.stdout)["seal"]
    )["metadata"]
    assert record["accepted"] and record["receipts"] == receipts
    assert record["diagnostics"]["agentfem"]["orders"] == pytest.approx([2, 2])
    assert record["external"]["submissions"]["submitted"]["source"] == "sampled_fields"
    assert invoke("review").returncode != 0


def test_no_repinning_a_coarse_grid_as_fine_and_no_silent_switch(kit, tmp_path):
    receipts = tables(kit, tmp_path)
    models = kit["read"](tmp_path, receipts)
    plan = kit["freeze"](models, tmp_path / "plan", receipts)
    updated = tables(kit, tmp_path / "new", perturb=0.002)
    with pytest.raises(ValueError, match="switch"):
        kit["confirm"](
            kit["read"](tmp_path / "new", updated),
            tmp_path / "bad",
            updated,
            tmp_path / "plan",
            plan["seal"],
        )
    shutil.copytree(tmp_path / "external/0", tmp_path / "external/2", dirs_exist_ok=True)
    receipts["external"][2] = receipts["external"][0]
    with pytest.raises(ValueError, match="repeated"):
        kit["read"](tmp_path, receipts)


def test_convergence_is_independent_of_close_agreement(kit):
    def same(query):
        return {"rise": kit["exact"](query)["rise"] * 1.0001}

    models = {key: [same] * 3 for key in kit["SOURCES"]}
    report = kit["convergence"](models)
    assert report["between"][-1]["within_limits"]
    assert report["agentfem"]["orders"] == [0, 0]
    assert not report["accepted"]
    zeros = kit["convergence"]({name: [kit["exact"]] * 3 for name in kit["SOURCES"]})
    assert not zeros["accepted"] and zeros["external"]["orders"] == [None, None]


@pytest.mark.skipif(importlib.util.find_spec("skfem") is None, reason="optional scikit-fem")
def test_independent_solver_at_physical_points(kit):
    writer = runpy.run_path(str(SOURCE / "solve.py"))
    loads = kit["inputs"](kit["PUBLIC"])
    data, _ = writer["triangles"](52, 44, kit["POINTS"], loads["b"])
    stats = kit["errors"](kit["exact"](loads)["rise"], data)
    assert stats["within_limits"] and stats["max_absolute_K"] < 0.05
    rod = runpy.run_path(str(SOURCE / "rod.py"))
    for b in loads["b"]:
        assert np.max(np.abs(rod["solve"](b) - 10 * np.log1p(b * rod["X"]) / b)) < 1e-3


@pytest.mark.skipif(
    os.environ.get("AGENTFEM_REQUIRE_SAMPLES") != "1",
    reason="explicit two-solver acceptance run",
)
def test_both_installed_solvers_on_three_nonmatching_grids(kit, tmp_path):
    def produce(name):
        negative = name == "swapped"
        run = subprocess.run(
            [
                sys.executable,
                "-B",
                str(SOURCE / "solve.py"),
                "external" if negative else name,
                name,
                *(["--swap"] if negative else []),
            ],
            cwd=tmp_path,
            timeout=120,
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, "AGENTFEM_TELEMETRY": "off"},
        )
        assert run.returncode == 0, run.stderr
        return json.loads(run.stdout)

    receipts = {key: produce(key) for key in kit["EXPECTED"]}
    models = kit["read"](tmp_path, receipts)
    plan = kit["freeze"](models, tmp_path / "frozen", receipts)
    assert plan["ready"]
    result = kit["confirm"](
        models, tmp_path / "review", receipts, tmp_path / "frozen", plan["seal"]
    )
    assert result["accepted"]
