from __future__ import annotations

from types import SimpleNamespace

from agentfem import fracture

from agentfem_learning.neural_fields.xdem import (
    center_crack_domain_problem,
    finite_domain_spec,
    run_convergence_slices,
    run_finite_domain_convergence,
    xvem_mixed_mode_domain_problem,
)
from agentfem_learning.neural_fields.xdem.reference import ReferenceTrainingOptions


def _outcome(scale):
    reports = tuple(
        SimpleNamespace(
            tip_id=tip_id,
            k_i=scale * value,
            k_ii=0.0,
            j_integral=scale * scale * value,
            path_variation=0.01,
        )
        for tip_id, value in (
            ("lower:start", 1.0),
            ("lower:end", 1.1),
            ("upper:start", 1.1),
            ("upper:end", 1.0),
        )
    )
    return SimpleNamespace(
        metrics={"relative_boundary_error": 0.01},
        stress_intensity=SimpleNamespace(reports=reports),
    )


def test_multi_axis_convergence_keeps_four_tip_evidence_and_accepts_stable_levels():
    scales = {
        ("network", "coarse"): 0.96,
        ("network", "fine"): 1.0,
        ("integration", "coarse"): 0.97,
        ("integration", "fine"): 1.0,
        ("seed", "2026"): 1.01,
        ("seed", "2027"): 1.0,
        ("rings", "24x96"): 0.98,
        ("rings", "36x144"): 1.0,
    }

    def runner(controls):
        return _outcome(scales[(controls["axis"], controls["level"])])

    slices = {
        axis: tuple(
            (level, {"axis": axis, "level": level})
            for level in levels
        )
        for axis, levels in {
            "network": ("coarse", "fine"),
            "integration": ("coarse", "fine"),
            "seed": ("2026", "2027"),
            "rings": ("24x96", "36x144"),
        }.items()
    }
    required_tips = ("lower:start", "lower:end", "upper:start", "upper:end")
    report = run_convergence_slices(
        slices,
        runner=runner,
        relative_tolerance=0.08,
        required_tip_ids=required_tips,
    )
    summary = report.summary()
    assert summary["status"] == "accepted"
    assert summary["field_status"] == "not_evaluated"
    assert {item["axis"] for item in summary["axes"]} == set(slices)
    assert all(len(case["tips"]) == 4 for case in summary["cases"])
    assert all(axis["complete_tip_set"] for axis in summary["axes"])
    assert all(len(axis["relative_changes_by_tip"]) == 4 for axis in summary["axes"])


def test_near_zero_mode_remains_visible_and_does_not_bypass_component_gate():
    import pytest

    def runner(controls):
        outcome = _outcome(1.0)
        outcome.stress_intensity.reports[-1].k_ii = controls["value"]
        return outcome

    def report(value):
        return run_convergence_slices(
            {"seed": [("a", {"value": -0.001}), ("b", {"value": value})]}, runner=runner
        )

    axis = report(0.001).axis_status("seed")
    assert axis["status"] == "uncertain"
    row = axis["relative_changes_by_tip"]["upper:end"]
    assert row["k_ii"] == 2 and row["sif_vector"] < 0.003
    with pytest.raises(ValueError, match="Non-finite"):
        report(float("nan"))


def test_seed_gate_uses_all_pairs_even_when_last_two_match():
    import pytest

    draws = [("one", {"s": 0.7}), ("two", {"s": 1.0}), ("three", {"s": 1.0})]
    for sequence in (draws, list(reversed(draws))):
        axis = run_convergence_slices(
            {"seed": sequence}, runner=lambda c: _outcome(c["s"])
        ).axis_status("seed")
        assert axis["status"] == "uncertain"
        assert len(axis["pairs"]) == 3
        assert axis["maximum_change"] == pytest.approx(0.51)
    with pytest.raises(ValueError, match="Duplicate convergence level"):
        run_convergence_slices({"seed": draws * 2}, runner=lambda c: _outcome(c["s"]))


def test_incompatible_and_repeated_tips_are_never_accepted(tmp_path):
    import json

    import pytest

    def run(c):
        row = _outcome(1)
        for tip in row.stress_intensity.reports:
            tip.tip_id = c["prefix"] + tip.tip_id
        return row

    report = run_convergence_slices(
        {"rings": [("a", {"prefix": "a"}), ("b", {"prefix": "b"})]}, runner=run
    )
    assert report.status == "uncertain"
    path = report.write(tmp_path / "incomplete.json")
    assert json.loads(path.read_bytes())["axes"][0]["maximum_change"] is None
    repeated = _outcome(1)
    repeated.stress_intensity.reports[0].tip_id = "lower:end"
    with pytest.raises(ValueError, match="Duplicate tip"):
        run_convergence_slices({"seed": [("a", {})]}, runner=lambda _: repeated)


def test_stable_tips_cannot_hide_a_failed_field_even_on_coarse_level():
    report = run_convergence_slices(
        {"network": [(str(i), {"i": i}) for i in range(3)]},
        runner=lambda controls: _outcome(1 + controls["i"] * 0.001),
        assess=lambda outcome: {"accepted": outcome.stress_intensity.reports[0].k_i > 1},
    )
    assert report.axis_status("network")["status"] == "accepted"
    assert report.field_status == "uncertain"
    assert report.status == "uncertain"


def test_energy_consistency_distinguishes_end_load_from_ramp_work():
    from agentfem_learning.neural_fields.xdem._quality import energy_errors

    problem = SimpleNamespace(conditions=(
        SimpleNamespace(kind="traction", value=(0.0, 2.0)),
        SimpleNamespace(kind="displacement", value=(0.0, None)),
    ))
    values = {
        "training_internal_energy": 0.5, "refined_internal_energy": 1.0,
        "validation_internal_energy": 1.0, "validation_external_work": 2.0,
    }
    errors = energy_errors(problem, values)
    assert errors["training_refinement_energy_gap"] == 0.5
    assert errors["relative_clapeyron_residual"] == 0
    values["validation_external_work"] = 1.0
    assert energy_errors(problem, values)["relative_clapeyron_residual"] == 0.5
    zeros = dict.fromkeys(values, 0.0)
    assert energy_errors(problem, zeros)["relative_clapeyron_residual"] == 1.0
    problem.conditions[0].value = (0.0, 0.0)
    assert "relative_clapeyron_residual" not in energy_errors(problem, zeros)
    problem.conditions[0].value = (0.0, 2.0)
    problem.conditions[1].value = (0.5, None)
    assert "relative_clapeyron_residual" not in energy_errors(problem, values)


def test_finite_domain_convergence_runs_four_axes_sequentially(tmp_path):
    material = fracture.linear_elastic_fracture_material(
        young_modulus=1000.0,
        poisson_ratio=0.25,
        assumption="plane_strain",
    )
    problem = center_crack_domain_problem(material, remote_stress=1.0)
    report = run_finite_domain_convergence(
        finite_domain_spec(problem, domain_samples=64, boundary_samples=16),
        ReferenceTrainingOptions(
            adam_epochs=1,
            lbfgs_steps=0,
            hidden_layers=(4,),
            seed=11,
        ),
        network_layers=((4,), (6,)),
        integration_counts=(64, 96),
        quadrature_variants=(0, 1),
        seeds=(11, 12),
        ring_resolutions=((8, 24), (10, 32)),
        relative_tolerance=1.0,
        path_variation_tolerance=1.0,
        output=tmp_path / "convergence.json",
    )

    assert report.axes == ("network", "integration", "quadrature", "seed", "rings")
    assert len(report.cases) == 10
    assert report.field_status == "uncertain"
    assert report.status == "uncertain"
    for case in report.cases:
        assessment = case.controls["field_assessment"]
        assert assessment["checks"]["energy_refinement"]["maximum"] == 0.03
        assert assessment["checks"]["outer_traction"]["maximum"] == 0.05
        assert assessment["benchmark"]["status"] == "failed"
    assert all(case.controls["training_grid"] for case in report.cases)
    assert all(len(case.tips) == 2 for case in report.cases)
    assert (tmp_path / "convergence.json").is_file()


def test_boundary_crack_convergence_excludes_inactive_mouth():
    problem = xvem_mixed_mode_domain_problem()
    report = run_finite_domain_convergence(
        finite_domain_spec(problem, domain_samples=64, boundary_samples=16),
        ReferenceTrainingOptions(adam_epochs=1, lbfgs_steps=0, hidden_layers=(4,), seed=11),
        network_layers=((4,), (6,)),
        integration_counts=(64, 96),
        seeds=(11, 12),
        ring_resolutions=((8, 24), (10, 32)),
    )
    assert report.required_tip_ids == problem.active_tip_ids
    assert len(report.required_tip_ids) == 1
    assert all(report.axis_status(axis)["complete_tip_set"] for axis in report.axes)


def test_domain_sweep_preserves_physical_crack_load_and_target_spacing(monkeypatch):
    import runpy
    from pathlib import Path

    directory = Path(__file__).resolve().parents[1] / "examples/finite_domain_benchmarks"
    monkeypatch.syspath_prepend(str(directory))
    controls = runpy.run_path(str(directory / "domain_audit.py"))["domain_controls"]
    material = fracture.linear_elastic_fracture_material(
        young_modulus=1000.0, poisson_ratio=0.25, assumption="plane_strain"
    )

    def settings(span, count, **overrides):
        problem = center_crack_domain_problem(
            material, half_width=span, half_height=span, **overrides
        )
        return controls({"metadata": {
            "specification": finite_domain_spec(problem, domain_samples=count).summary(),
            "training": {"seed": 2026, "hidden_layers": [48] * 3},
            "provider_version": "test",
        }})[1]

    base = settings(8, 4096)
    assert settings(12, 9216) == base
    assert settings(16, 16384) == base
    assert settings(12, 4096) != base
    assert settings(12, 9216, remote_stress=2.0) != base
    assert settings(12, 9216, half_crack_length=1.5) != base


def test_unequal_reflection_checks_physics_and_opposite_tip_ids(monkeypatch):
    import json
    import runpy
    from pathlib import Path

    import pytest

    from agentfem_learning.neural_fields.xdem import two_collinear_cracks_domain_problem

    directory = Path(__file__).resolve().parents[1] / "examples/finite_domain_benchmarks"
    monkeypatch.syspath_prepend(str(directory))
    script = runpy.run_path(str(directory / "reflection_audit.py"))
    normalize, compare = script["normalize"], script["compare"]
    material = fracture.linear_elastic_fracture_material(
        young_modulus=1000.0, poisson_ratio=0.25, assumption="plane_strain"
    )

    def source(left=1, right=0.75):
        problem = two_collinear_cracks_domain_problem(
            material, half_crack_length=left, right_half_crack_length=right
        )
        return {"metadata": {
            "specification": json.loads(json.dumps(finite_domain_spec(problem).summary())),
            "training": {"seed": 2026, "hidden_layers": [48] * 3},
            "provider_version": "test",
        }}

    base = normalize(source())
    other = normalize(source(0.75, 1))
    assert base[0] == other[0] and base[1] == other[1][::-1]
    with pytest.raises(ValueError, match="unequal"):
        normalize(source(1, 1))
    for key, value in (("reference_scale", 100), ("relative_tolerance", 0.9)):
        data = source()
        meta = data["metadata"]["specification"]["metadata"]["scientific_problem"]["metadata"]
        (meta if key == "reference_scale" else meta["reference"])[key] = value
        with pytest.raises(ValueError, match="contract"):
            normalize(data)
    data = source()
    problem = data["metadata"]["specification"]["metadata"]["scientific_problem"]
    problem["conditions"][0]["value"][0] = 0.01
    with pytest.raises(ValueError, match="tractions"):
        normalize(data)
    tips = [
        {"tip_id": tip, "K_I": k, "K_II": 0, "J": k**2}
        for k, tip in enumerate(script["PAIRS"], 1)
    ]
    reflected = [dict(row, tip_id=script["PAIRS"][row["tip_id"]]) for row in tips]
    check = compare(tips, reflected, 1)
    assert all(row["opening_difference"] == 0 for row in check.values())
    assert compare(tips, tips, 1)["left:start"]["opening_difference"] > 0
    with pytest.raises(ValueError, match="distinct"):
        compare(tips, tips[:-1] + [tips[0]], 1)
    for field in ("K_I", "K_II", "J"):
        with pytest.raises(ValueError):
            compare(tips, [dict(row, **{field: float("nan")}) for row in reflected], 1)


def test_interaction_study_requires_full_grid_and_resolves_signed_gaps(monkeypatch, tmp_path):
    import json
    import runpy
    from pathlib import Path

    import pytest

    from agentfem_learning.neural_fields.xdem import two_collinear_cracks_domain_problem

    directory = Path(__file__).resolve().parents[1] / "examples/finite_domain_benchmarks"
    monkeypatch.syspath_prepend(str(directory))
    script = runpy.run_path(str(directory / "interaction_audit.py"))
    contrast = script["interaction"]
    rows = [
        {"tip_id": tip, "expected_k_i": x, "actual_k_i": y}
        for tip, x, y in (
            ("left:start", 1, 1.01), ("left:end", 1.01, 1),
            ("right:start", 0.95, 0.95), ("right:end", 0.90, 0.9),
        )
    ]
    assert contrast(rows)["left"]["relative_error"] == pytest.approx(2)
    assert contrast(rows[::-1])["right"]["relative_error"] == 0
    with pytest.raises(ValueError, match="distinct"):
        contrast(rows[:3])
    material = fracture.linear_elastic_fracture_material(
        young_modulus=1000.0, poisson_ratio=0.25, assumption="plane_strain"
    )

    def save(spacing, order, mode_count=None, seed=2026):
        from dataclasses import replace

        base = two_collinear_cracks_domain_problem(
            material, right_half_crack_length=0.75, half_center_spacing=spacing
        )
        problem = replace(base, metadata={
            **base.metadata, "sheet_order": order, "neural_representation": "elastic_sheet_potentials",
        })
        record = {"metadata": {
            "specification": finite_domain_spec(problem).summary(),
            "training": {"seed": seed, "hidden_layers": [48] * 3},
            "provider_version": "test",
            "tip_enrichment": {
                "parameterization": "trainable_segment_potentials",
                "sheet_order": order,
                "crack_ids": ["left", "right"],
                "amplitudes": [[[0, 0]] * (mode_count or order)] * 2,
            },
        }}
        target = tmp_path / f"{spacing}-{order}-{mode_count}-{seed}.json"
        target.write_text(json.dumps(record))
        return target

    evaluate = script["evaluate"]
    one = save(1.2, 2)
    with pytest.raises(ValueError, match="full spacing"):
        evaluate([one, save(1.2, 4), save(1.5, 2)])
    with pytest.raises(ValueError, match="once"):
        evaluate([one, one])
    with pytest.raises(ValueError, match="only spacing"):
        evaluate([one, save(1.5, 2, seed=2027)])
    with pytest.raises(ValueError, match="mode count"):
        evaluate([one, save(1.5, 4, mode_count=2)])
