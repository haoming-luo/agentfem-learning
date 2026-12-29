# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Compare a locally built source archive with the public teaching materials."""

import os
import tarfile
from pathlib import Path, PurePosixPath

import pytest


def _compare(root, archive):
    # Never extract or run an archive to check its inventory. In particular,
    # do not allow generated answers, checkpoints or solver output into examples.
    expected = {
        item.relative_to(root).as_posix(): item
        for pattern in (
            "docs/*.md",
            "examples/*.py",
            "examples/*/*.py",
            "examples/*/*.md",
            "examples/learned_constitutive_denim/cyclic_patch/*.py",
            "examples/learned_constitutive_denim/cyclic_patch/*.md",
            "examples/learned_constitutive_denim/calibration_evidence_template.json",
            "examples/xdem_project/agentfem.toml",
            "examples/model_releases/agentfem.toml",
        )
        for item in root.glob(pattern)
    }
    seen = set()
    top = archive.name.removesuffix(".tar.gz")
    with tarfile.open(archive, mode="r:gz") as package:
        for member in package:
            path = PurePosixPath(member.name).relative_to(top)
            if member.isdir() or not path.parts or path.parts[0] not in {"examples", "docs"}:
                continue
            name = str(path)
            assert name in expected and name not in seen, f"unexpected: {name}"
            assert member.isfile() and not expected[name].is_symlink()
            assert member.size == expected[name].stat().st_size
            assert package.extractfile(member).read() == expected[name].read_bytes(), name
            seen.add(name)
    missing = sorted(expected.keys() - seen)
    assert not missing, f"missing: {missing}"


@pytest.mark.parametrize("error", ["missing", "extra", "changed"])
def test_archive_detects_lost_or_unintended_materials(tmp_path, error):
    from io import BytesIO

    doc = tmp_path / "docs" / "guide.md"
    doc.parent.mkdir()
    doc.write_bytes(b"v1")
    source = tmp_path / "lab.tar.gz"
    with tarfile.open(source, mode="w:gz") as package:
        if error != "missing":
            package.add(doc, arcname="lab/docs/guide.md")
        if error == "extra":
            package.addfile(tarfile.TarInfo("lab/examples/outputs/tmp.json"), BytesIO())
    if error == "changed":
        doc.write_bytes(b"v2")
    with pytest.raises(AssertionError, match="guide.md|tmp.json"):
        _compare(tmp_path, source)


def test_built_source_archive():
    archive = os.getenv("AGENTFEM_LEARNING_SDIST")
    if not archive:
        pytest.skip("set AGENTFEM_LEARNING_SDIST to the locally built .tar.gz")
    _compare(Path(__file__).resolve().parents[1], Path(archive))
