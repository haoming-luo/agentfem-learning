from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

from agentfem import extensions, models, studies

from acceptance_gate import EXPECTED_PROVIDERS, evaluate
from agentfem_learning.neural_fields.xdem import mode_iii_tip_spec


def test_extension_acceptance_consumes_common_result_contract(
    tmp_path: Path,
    monkeypatch,
):
    extensions.load_extension("agentfem-learning.xdem")
    model = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_strain"),
        name="acceptance_reference",
    )
    result = model.step(
        target=mode_iii_tip_spec(),
        epochs=500,
        output=tmp_path,
        seed=2026,
    ).solve_result()
    assert result.trust_level == "verified"

    report = evaluate(
        tmp_path / "result.json",
        require_installed_wheels=False,
    )
    assert report["status"] == "passed"
    assert report["acceptance_scope"] == "runtime"
    assert report["core_modified"] is None
    assert report["simulation_result"] == "passed"
    assert report["artifact_integrity"] is True
    assert report["providers"] == tuple(sorted(EXPECTED_PROVIDERS))
    assert report["providers"] == (
        "xdem_finite_domain_lefm_neural_field",
        "xdem_reference_neural_field",
        "xdem_vector_lefm_neural_field",
    )

    core = tmp_path / "agentfem.whl"
    companion = tmp_path / "agentfem_learning.whl"
    receipts = {}
    for name, wheel in (("agentfem", core), ("agentfem-learning", companion)):
        member = name.replace("-", "_") + "/__init__.py"
        with ZipFile(wheel, "w") as archive:
            archive.writestr(member, b"# fixture")
        (tmp_path / member).parent.mkdir()
        (tmp_path / member).write_bytes(b"# fixture")
        receipts[name] = hashlib.sha256(wheel.read_bytes()).hexdigest()
    monkeypatch.setattr(
        "acceptance_gate._installed_archive",
        lambda name: (
            receipts[name],
            str(tmp_path),
        ),
    )
    installed = evaluate(
        tmp_path / "result.json",
        core_wheel=core,
        extension_wheel=companion,
        core_commit="a" * 40,
        companion_commit="b" * 40,
    )
    assert installed["status"] == "passed"
    assert installed["acceptance_scope"] == "release"
    assert installed["core_modified"] is False
    assert installed["core_commit"] == "a" * 40
    assert installed["companion_commit"] == "b" * 40
    assert len(installed["core_wheel_sha256"]) == 64
    assert len(installed["extension_wheel_sha256"]) == 64
    companion.write_bytes(b"wrong candidate")
    (tmp_path / "agentfem" / "__init__.py").write_bytes(b"# local change")
    mismatch = evaluate(
        tmp_path / "result.json",
        core_wheel=core,
        extension_wheel=companion,
        core_commit="a" * 40,
        companion_commit="b" * 40,
    )
    assert mismatch["status"] == "failed"
    assert mismatch["simulation_result"] == "passed"
    assert mismatch["core_modified"] is True
    assert mismatch["installations"]["agentfem"]["receipt_matches"]
    assert not mismatch["installations"]["agentfem"]["package_files_match"]
    assert not mismatch["installations"]["agentfem-learning"]["wheel_installed"]


def test_gate_rebuilds_tip_results_from_the_actual_rings():
    import json
    from copy import deepcopy

    import pytest
    from agentfem import fracture

    from acceptance_gate import _rebuild_tips
    from agentfem_learning.neural_fields.xdem import (
        tip_integration_plan,
        two_collinear_cracks_domain_problem,
    )

    problem = two_collinear_cracks_domain_problem(
        fracture.linear_elastic_fracture_material(
            young_modulus=1e5,
            poisson_ratio=0.3,
            assumption="plane_strain",
        )
    )
    plan = tip_integration_plan(problem.cracks, bounds=problem.domain.bounds)
    rows = []
    for tip, radii in plan.radii_by_tip.items():
        rows.append(
            fracture.stress_intensity_report(
                crack=problem.cracks,
                tip_id=tip,
                integration_radii=radii,
                k_i=[1.0] * len(radii),
                k_ii=[0.0] * len(radii),
                j_integral=[0.01] * len(radii),
            ).summary()
        )
    record = json.loads(
        json.dumps(
            {
                "crack_fingerprint": problem.cracks.fingerprint,
                "integration_plan": plan.summary(),
                "reports": rows,
            }
        )
    )
    assert set(_rebuild_tips(problem, record)) == set(problem.active_tip_ids)
    duplicated = deepcopy(record)
    duplicated["reports"].append(duplicated["reports"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        _rebuild_tips(problem, duplicated)
    for key in ("J_by_radius", "K_I_by_radius", "K_II_by_radius", "integration_radii"):
        broken = deepcopy(record)
        broken["reports"][-1][key][0] += 0.1
        with pytest.raises(ValueError, match="Inconsistent"):
            _rebuild_tips(problem, broken)
    record["integration_plan"]["relative_path_tolerance"] = 0.081
    with pytest.raises(ValueError, match="plan"):
        _rebuild_tips(problem, record)
