# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent users need an installed core only; never execute author code on review."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1] / "examples" / "field_review_kit"

SCRIPT = """
import runpy,sys
from pathlib import Path
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'torch','neuralop','agentfem_learning','dolfinx','mpi4py','petsc4py'
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
sys.argv=sys.argv[1:]
sys.path.insert(0,str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0],run_name="__main__")
"""


def call(path, *args, code=0):
    proc = subprocess.run(
        [sys.executable, "-B", "-c", SCRIPT, str(path), *map(str, args)],
        check=False,
        env={**os.environ, "AGENTFEM_TELEMETRY": "off"},
        cwd=path.parent,
        text=True,
        capture_output=True,
        timeout=40,
    )
    if proc.returncode == 1 and "feature_missing:" in proc.stderr:
        if os.environ.get("AGENTFEM_REQUIRE_FIELD_KIT") == "1":
            pytest.fail(proc.stderr)
        assert not proc.stdout
        pytest.skip("Paired core not installed; legacy refusal verified.")
    assert proc.returncode == code, proc.stderr
    return proc.stdout.strip() if code != 1 else proc.stderr


def test_readme_routes_taper_without_companion_or_backend(tmp_path):
    from math import log1p

    example = "examples/structural_transfer/quickstart.py"
    shutil.copy(KIT.parents[1] / example, tmp_path)
    report = json.loads(call(tmp_path / "quickstart.py"))
    assert report["selection"]["accepted"] is True
    direct, fallback = report["queries"]
    assert direct["source"] == "linear" and direct["taper"] == 0.24
    assert fallback["source"] == "high_fidelity_fallback" and fallback["taper"] == 0.65
    readme = (KIT.parents[1] / "README.md").read_text(encoding="utf-8")
    for row, tol in ((direct, 0.01), (fallback, 1e-12)):
        b = row["taper"]
        assert row["tip_um"] == pytest.approx(50 * log1p(b) / b, rel=tol)
        assert f"| {b} | {row['tip_um']:.2f} μm |" in readme
    assert sorted(tmp_path.iterdir()) == [tmp_path / "quickstart.py"]


@pytest.fixture
def users(tmp_path):
    for folder, script in (("model", "author.py"), ("lab", "review.py")):
        path = tmp_path / folder
        path.mkdir()
        shutil.copy(KIT / script, path)
        shutil.copy(KIT / "problem.py", path)
    return tmp_path / "model" / "author.py", tmp_path / "lab" / "review.py"


def test_weight_free_answer_transfer_and_local_replay(users):
    author, review = users
    pin = call(author, "answers")
    answers = author.parent / "answers"
    assert {f.name for f in answers.iterdir()} == {"manifest.json", "arrays.npz"}
    assert not any(
        x in (answers / "manifest.json").read_text()
        for x in (str(author.parent), "cwd", "executable", "sys.path", "file://")
    )
    shutil.copytree(answers, review.parent / "input")
    author.rename(author.with_suffix(".offline"))
    frozen = json.loads(call(review, "freeze", "input", pin, "plan"))
    assert frozen["status"] == "frozen" and frozen["accepted"] is False
    assert json.loads(call(review, "inspect", "plan", frozen["seal"])) == frozen
    assert "Frozen plan changed" in call(
        review, "confirm", "input", pin, "wrong", "--plan", "bad", code=1
    )
    assert "fingerprint" in call(
        review, "confirm", "input", "bad", "bad-pin", "--plan", frozen["plan"], code=1
    )
    confirmed = json.loads(
        call(review, "confirm", "input", pin, "run", "--plan", frozen["plan"])
    )
    assert confirmed["accepted"] and confirmed["scope"] == "submitted_answers_only"
    assert confirmed["evaluation"].startswith("sha256:")
    assert confirmed["coverage"] == 1.0
    assert confirmed["plan"] == frozen["plan"]
    assert call(review, "confirm", "input", pin, "run", "--plan", frozen["plan"], code=1)
    (review.parent / "input").rename(review.parent / "not-available")
    assert json.loads(call(review, "inspect", "run", confirmed["seal"])) == confirmed
    path = review.parent / "run" / "result.json"
    record = json.loads(path.read_text())
    record["metadata"]["field_evaluation"]["accepted"] = False
    path.write_text(json.dumps(record))
    assert "Unexpected result seal" in call(review, "inspect", "run", confirmed["seal"], code=1)


def test_negative_control_preserved(users):
    author, review = users
    pin = call(author, "weak", "--negative")
    failed = json.loads(call(review, "freeze", author.parent / "weak", pin, "no", code=2))
    assert not failed["accepted"] and failed["status"] == "no_candidate"
    assert failed["plan"] is None
    assert json.loads(call(review, "inspect", "no", failed["seal"], code=2)) == failed


def test_preflight_is_read_only_and_not_a_score(users):
    author, review = users
    pin = call(author, "fields")
    folder = author.parent / "fields"
    before = set(review.parent.iterdir())
    assert json.loads(call(review, "check", folder, pin)) == {
        "status": "ready_for_review",
        "accepted": False,
        "requests": 15,
        "scope": "submitted_answers_only",
    }
    assert "fingerprint" in call(review, "check", folder, "0" * 64, code=1)
    (folder / "extra.txt").write_text("extra")
    assert "dedicated directory" in call(review, "freeze", folder, pin, "declined", code=1)
    assert set(review.parent.iterdir()) == before
