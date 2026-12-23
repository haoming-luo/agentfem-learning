from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from agentfem import extensions, fracture, models, studies
from agentfem.step_providers import step_providers

from agentfem_learning.neural_fields.xdem import (
    CrackOpeningSIFReport2D,
    UnsupportedFiniteDomainError,
    XDEMFiniteDomainStep,
    center_crack_domain_problem,
    center_crack_exact_solution_problem,
    collinear_pair_reference,
    crack_opening_sif_reports,
    displacement_bc,
    finite_domain_spec,
    point_displacement,
    rectangular_domain,
    static_crack_problem,
    stress_intensity_reports,
    tip_integration_plan,
    traction_bc,
    two_collinear_cracks_domain_problem,
    two_collinear_cracks_reference,
    xvem_mixed_mode_domain_problem,
)
from agentfem_learning.neural_fields.xdem.finite_domain_solver import (
    FiniteDomainVectorNetwork,
    problem_from_spec,
    train_finite_domain,
)
from agentfem_learning.neural_fields.xdem.reference import ReferenceTrainingOptions


def _material():
    return fracture.linear_elastic_fracture_material(
        young_modulus=210.0e9,
        poisson_ratio=0.3,
        assumption="plane_strain",
    )


def _two_cracks():
    return fracture.crack_set(
        fracture.segment("lower", start=(-1.0, -0.5), end=(1.0, -0.5)),
        fracture.segment("upper", start=(-1.0, 0.5), end=(1.0, 0.5)),
        name="two_separated_cracks",
    )


def test_finite_domain_contract_preserves_boundaries_cracks_and_tip_identity():
    problem = static_crack_problem(
        domain=rectangular_domain((-3.0, 3.0, -2.0, 2.0), name="plate"),
        material=_material(),
        cracks=_two_cracks(),
        conditions=(
            displacement_bc("fixed_left", "left", (0.0, 0.0)),
            traction_bc("pull_right", "right", (1.0e6, 0.0)),
        ),
        name="two_crack_plate",
    )
    spec = finite_domain_spec(problem, domain_samples=512, boundary_samples=64)

    assert problem.tip_ids == (
        "lower:start",
        "lower:end",
        "upper:start",
        "upper:end",
    )
    assert problem.summary()["rigid_body_constraint_rank"] == 3
    assert spec.metadata["problem"] == "finite_domain_static_xdem_d"
    assert spec.metadata["executable"] is True
    assert spec.metadata["external_benchmark_verified"] is False
    assert len(spec.representations[0].enrichments) == 4
    assert spec.required_checks[-3:] == (
        "per_tip_stress_intensity",
        "stress_intensity_path_variation",
        "optimization_repeatability",
    )
    json.dumps(spec.summary())


def test_finite_domain_contract_fails_closed_for_boundary_cracks_and_rigid_modes():
    domain = rectangular_domain((-1.0, 1.0, -1.0, 1.0))
    boundary_crack = fracture.crack_set(
        fracture.segment("edge", start=(-1.0, 0.0), end=(0.0, 0.0))
    )
    with pytest.raises(UnsupportedFiniteDomainError, match="cannot be an active"):
        static_crack_problem(
            domain=domain,
            material=_material(),
            cracks=boundary_crack,
            conditions=(displacement_bc("fixed", "left", (0.0, 0.0)),),
        )

    supported_boundary_crack = fracture.crack_set(
        fracture.segment(
            "edge",
            start=(-1.0, 0.0),
            end=(0.0, 0.0),
            metadata={"active_ends": ("end",)},
        )
    )
    supported = static_crack_problem(
        domain=domain,
        material=_material(),
        cracks=supported_boundary_crack,
        conditions=(displacement_bc("fixed", "left", (0.0, 0.0)),),
    )
    assert supported.tip_ids == ("edge:start", "edge:end")
    assert supported.active_tip_ids == ("edge:end",)

    internal = fracture.crack_set(
        fracture.segment("main", start=(-0.5, 0.0), end=(0.5, 0.0))
    )
    with pytest.raises(UnsupportedFiniteDomainError, match="rigid-body modes"):
        static_crack_problem(
            domain=domain,
            material=_material(),
            cracks=internal,
            conditions=(displacement_bc("x_only", "left", (0.0, None)),),
        )


def test_point_gauges_remove_rigid_modes_without_clamping_remote_boundaries(tmp_path):
    material = _material()
    single = center_crack_domain_problem(material, remote_stress=1.0e6)
    double = two_collinear_cracks_domain_problem(material, remote_stress=1.0e6)

    assert single.summary()["rigid_body_constraint_rank"] == 3
    assert double.summary()["rigid_body_constraint_rank"] == 3
    assert single.tip_ids == ("main:start", "main:end")
    assert double.tip_ids == (
        "left:start",
        "left:end",
        "right:start",
        "right:end",
    )
    assert sum(hasattr(item, "point") for item in double.conditions) == 2
    restored = finite_domain_spec(double, domain_samples=128, boundary_samples=16)
    summary = restored.metadata["scientific_problem"]
    assert [item.get("location") for item in summary["conditions"]][-2:] == [
        "point",
        "point",
    ]
    network = FiniteDomainVectorNetwork(
        single,
        displacement_scale=1.0e6 * 24.0 / 210.0e9,
        hidden_layers=(8,),
    )
    assert network.representation_family == "riemann_sheet_coordinate"
    assert len(network.jump_networks) == 0
    assert network.regular_network[0].in_features == 4
    assert network.has_hard_point_gauge is True
    assert network.tip_amplitudes[:, 0].detach().numpy() == pytest.approx(
        np.sqrt(np.pi / 2.0)
    )
    assert network.tip_amplitudes[:, 1].detach().numpy() == pytest.approx(0.0)
    gauge_displacement = network(network.gauge_points)
    rows = torch.arange(3)
    assert torch.allclose(
        gauge_displacement[rows, network.gauge_components],
        network.gauge_values,
        atol=1.0e-13,
        rtol=0.0,
    )
    sample = torch.tensor(((0.0, 0.25), (0.5, -0.25)), dtype=torch.float64)
    components = network.raw_displacement_components(sample)
    assert set(components) == {"crack_coordinate_network", "williams_tip"}
    assert torch.allclose(sum(components.values()), network._raw_displacement(sample))
    smoke = train_finite_domain(
        finite_domain_spec(single, domain_samples=128, boundary_samples=16),
        ReferenceTrainingOptions(
            adam_epochs=2,
            lbfgs_steps=0,
            hidden_layers=(8,),
            seed=2026,
        ),
    )
    assert np.all(np.isfinite(smoke.losses))
    assert len(smoke.stress_intensity.reports) == 2
    assert smoke.metrics["training_quadrature_weight_error"] < 1.0e-12
    result = XDEMFiniteDomainStep(
        finite_domain_spec(single, domain_samples=128, boundary_samples=16),
        options=ReferenceTrainingOptions(
            adam_epochs=2,
            lbfgs_steps=0,
            hidden_layers=(8,),
            seed=2027,
        ),
        output=tmp_path,
    ).solve_result()
    assert result.metadata["published_benchmark"]["status"] in {
        "accepted",
        "failed",
    }
    assert result.artifacts["published_benchmark"].is_file()
    import csv

    with result.artifacts["stress_intensity_csv"].open(newline="") as stream:
        tips = list(csv.DictReader(stream))
    original = result.metadata["stress_intensity"]["reports"]
    assert len(tips) == len(original) == 2
    for row, expected in zip(tips, original, strict=True):
        assert row["tip_id"] == expected["tip_id"]
        assert row["tip_status"] == expected["status"]
        assert row["stress_intensity_unit"] == expected["stress_intensity_unit"]
        assert row["j_unit"] == expected["j_unit"]
        for field in ("K_I", "K_II", "J", "path_variation"):
            assert float(row[field]) == expected[field]
    state = torch.load(tmp_path / "model_state.pt", weights_only=True, map_location="cpu")
    assert type(state["torch_version"]) is str and state["state_dict"]
    from agentfem_learning.neural_fields.xdem import load_finite_domain_field

    restored, field = load_finite_domain_field(tmp_path / "result.json")
    assert restored.tip_ids == single.tip_ids
    with np.load(tmp_path / "finite_domain_field.npz") as samples:
        coords = samples["coordinates"][:8]
        np.testing.assert_allclose(field.displacement(coords),samples["displacement"][:8],atol=1e-12)
    with pytest.raises(ValueError,match="seal"):
        load_finite_domain_field(tmp_path / "result.json",expected_seal="untrusted")
    from agentfem import provenance

    from agentfem_learning.neural_fields.xdem import export_finite_domain_view

    source = tmp_path / "result.json"
    pin = provenance.verify_manifest(source).seal_id
    derived = tmp_path / "derived.vtu"
    with pytest.raises(ValueError, match="seal"):
        export_finite_domain_view(source, derived, expected_seal="untrusted")
    assert not derived.exists()
    export_finite_domain_view(source, derived, expected_seal=pin)
    assert derived.read_bytes() == result.artifacts["paraview_discontinuous"].read_bytes()
    with pytest.raises(FileExistsError):
        export_finite_domain_view(source, derived, expected_seal=pin)
    assert provenance.verify_manifest(source).verified

    with pytest.raises(UnsupportedFiniteDomainError, match="outside the domain"):
        static_crack_problem(
            domain=rectangular_domain((-2.0, 2.0, -2.0, 2.0)),
            material=material,
            cracks=fracture.crack_set(
                fracture.segment("main", start=(-0.5, 0.0), end=(0.5, 0.0))
            ),
            conditions=(
                point_displacement("outside", (3.0, 0.0), (0.0, 0.0)),
                point_displacement("rotation", (2.0, -2.0), (None, 0.0)),
            ),
        )


def test_quadrature_variants_change_tiling_and_reject_aliases():
    from dataclasses import replace

    problem = center_crack_domain_problem(_material(), remote_stress=1.0e6)
    options = ReferenceTrainingOptions(adam_epochs=1, lbfgs_steps=0, hidden_layers=(4,))
    grids = set()
    for variant in (0, 1, 2):
        spec = finite_domain_spec(
            problem, domain_samples=256, boundary_samples=16, quadrature_variant=variant
        )
        assert spec.sampling[0].seed == spec.integration.training.seed
        outcome = train_finite_domain(spec, options)
        grids.add(outcome.quadrature_topology["training"]["fingerprint"])
    assert len(grids) == 3
    for invalid in (True, 1.1, -1, 3):
        with pytest.raises(ValueError, match="quadrature_variant"):
            finite_domain_spec(problem, quadrature_variant=invalid)
    rules = spec.integration
    alias = replace(
        rules.validation, count=rules.training.count, seed=rules.training.seed + 3
    )
    with pytest.raises(ValueError, match="Duplicate cut-domain"):
        train_finite_domain(replace(spec, integration=replace(rules, validation=alias)), options)


def test_face_penalty_changes_optimization_but_not_verification_grid():
    problem = center_crack_domain_problem(_material(), remote_stress=1.0e6)
    spec = finite_domain_spec(problem, domain_samples=128, boundary_samples=16)
    def run(weight):
        return train_finite_domain(
            spec, ReferenceTrainingOptions(adam_epochs=2, lbfgs_steps=0, hidden_layers=(8,),
                                           crack_face_penalty=weight)
        )
    plain, penalty = run(0), run(.001)
    assert penalty.losses[0] > plain.losses[0]
    assert np.isfinite(penalty.metrics["relative_crack_face_traction_error"])
    with pytest.raises(ValueError, match="crack_face_penalty"):
        ReferenceTrainingOptions(crack_face_penalty=float("nan"))


def test_localized_sheet_decays_has_two_faces_and_differentiable_axis():
    from dataclasses import replace
    problem = center_crack_domain_problem(_material(), remote_stress=1e6)
    problem = replace(problem, metadata={"neural_representation": "localized_sheet_gradient"})
    model = FiniteDomainVectorNetwork(problem, displacement_scale=1e-3, hidden_layers=(8,))
    points = torch.tensor([[0.,1e-8],[0.,-1e-8],[2.,0.],[10.,0.],[0.,1.]],
                          dtype=torch.float64, requires_grad=True)
    features = model.crack_features(points)
    assert features.shape == (5,4)
    assert features[0,1] > .99 and features[1,1] < -.99
    assert abs(features[3,0]) < abs(features[2,0])
    assert torch.isfinite(torch.autograd.grad(features.sum(),points)[0]).all()
    with pytest.raises(ValueError, match="away from crack tips"):
        model.crack_features(torch.tensor([[1.,0.]],dtype=torch.float64))


@pytest.mark.parametrize("assumption", ["plane_strain", "plane_stress"])
@pytest.mark.parametrize("order", [1, 2, 4, 8])
def test_elastic_sheet_modes_satisfy_bulk_navier_equations(assumption, order):
    from dataclasses import replace

    from agentfem_learning.neural_fields.xdem.finite_domain_solver import (
        _equilibrium_density,
        _material_parameters,
    )

    problem = two_collinear_cracks_domain_problem(
        fracture.linear_elastic_fracture_material(
            young_modulus=1e5, poisson_ratio=0.3, assumption=assumption
        )
    )
    problem = replace(problem, metadata={
        "neural_representation": "elastic_sheet_potentials",
        **({"sheet_order": order} if order != 2 else {}),
    })
    representation = finite_domain_spec(problem).representations[0]
    assert representation.features == ("coordinates",)
    assert representation.enrichments == ("xdem:elastic_sheet:left", "xdem:elastic_sheet:right")
    model = FiniteDomainVectorNetwork(problem, displacement_scale=4e-4, hidden_layers=(8,))
    assert tuple(model.tip_amplitudes.shape) == (2, order, 2)
    points = torch.tensor(
        [[-1.1, 0.1], [-2.0, -0.3], [0.03, 0.07], [3.1, -0.12]],
        dtype=torch.float64, requires_grad=True,
    )
    for i in range(model.tip_amplitudes.numel()):
        with torch.no_grad():
            model.tip_amplitudes.zero_()
            model.tip_amplitudes.view(-1)[i] = 1
        density = _equilibrium_density(
            model.elastic_sheet_displacement, points, _material_parameters(problem),
            create_graph=False,
        )
        assert float(density.max()) < 1e-22


def test_sheet_order_rejects_incompatible_or_ambiguous_controls():
    from dataclasses import replace

    problem = two_collinear_cracks_domain_problem(_material())
    from types import SimpleNamespace

    modified = finite_domain_spec(problem).summary()["metadata"]
    modified["scientific_problem"]["material"]["young_modulus"] *= 2
    with pytest.raises(ValueError, match="fingerprint"):
        problem_from_spec(SimpleNamespace(metadata=modified))
    with pytest.raises(ValueError, match="requires"):
        replace(problem, metadata={"sheet_order": 3})
    for order in [0, 9, True, 1.5, None, "2"]:
        with pytest.raises(ValueError, match="integer"):
            replace(problem, metadata={
                "neural_representation": "elastic_sheet_potentials", "sheet_order": order,
            })


def test_replay_rejects_hidden_geometry_precision_and_training_changes():
    from agentfem_learning.neural_fields.xdem.replay import _check_training, _restore_state

    model = FiniteDomainVectorNetwork(
        two_collinear_cracks_domain_problem(_material()), displacement_scale=4e-4, hidden_layers=(8,)
    )
    state = model.state_dict()
    _restore_state(model, state)
    original = model.tip_amplitudes.detach().clone()
    for key, replacement in (
        ("crack_lengths", state["crack_lengths"] * 2),
        ("gauge_values", state["gauge_values"] + 1),
        ("tip_amplitudes", original.float()),
        ("tip_amplitudes", original[:1]),
        ("tip_amplitudes", torch.full_like(original, float("nan"))),
    ):
        trial = {**state, "tip_amplitudes": original + 1, key: replacement}
        with pytest.raises(ValueError, match=key):
            _restore_state(model, trial)
        assert torch.equal(model.tip_amplitudes, original)
    saved = {"torch_version": "2", "training_options": {"seed": 1, "hidden_layers": (8,)}}
    declared = {"torch_version": "2", "seed": 1, "hidden_layers": [8], "resolved_device": "cpu"}
    _check_training(saved, declared)
    for change in ({"seed": True}, {"seed": 2}, {"torch_version": "other"}):
        with pytest.raises(ValueError, match="training"):
            _check_training(saved, {**declared, **change})


def test_bulk_audit_does_not_miss_a_residual_outside_the_first_rows():
    from types import SimpleNamespace

    from agentfem_learning.neural_fields.xdem.finite_domain_solver import equilibrium_audit

    class Field:
        domain_center = torch.zeros(2, dtype=torch.float64)

        def __call__(self, xy):
            return torch.stack((torch.relu(xy[:, 0]).square(), xy[:, 1] ** 2 * 0), dim=1)

    topology = SimpleNamespace(
        coordinates=np.array([[-1., 0.]] * 256 + [[1., 0.]] * 256),
        weights=np.array([3.] * 256 + [1.] * 256),
        cell_kinds=["regular"] * 256 + ["tip"] * 256, fingerprint="test",
    )
    params = {"young_modulus": 1., "poisson_ratio": 0., "assumption": "plane_stress",
                  "length_scale": 1., "stress_scale": 1.}
    report = equilibrium_audit(Field(), topology, params, chunk_size=83)
    assert report["legacy_prefix_rms"] == 0
    assert report["area_rms"] == pytest.approx(1)
    assert report["by_kind"]["tip"]["residual_fraction"] == pytest.approx(1)


def test_outer_traction_checks_loaded_and_natural_sides_separately():
    from agentfem_learning.neural_fields.xdem.finite_domain_solver import (
        _material_parameters,
        outer_traction_audit,
    )

    problem = two_collinear_cracks_domain_problem(_material(), remote_stress=1e6)
    parameters = {**_material_parameters(problem), "stress_scale": 1e6}
    nu = parameters["poisson_ratio"]
    scale = 1e6 * (1 + nu) / parameters["young_modulus"]

    class Uniform:
        domain_center = torch.zeros(2, dtype=torch.float64)

        def __init__(self, transverse):
            self.exx = scale * ((1 - nu) * transverse - nu)
            self.eyy = scale * ((1 - nu) - nu * transverse)

        def __call__(self, points):
            return points * points.new_tensor([self.exx, self.eyy])

    expected = outer_traction_audit(Uniform(0), problem, parameters, count=16)
    assert expected["count_per_side"] == 32
    assert expected["worst_relative_rms"] < 1e-12
    spurious = outer_traction_audit(Uniform(0.6), problem, parameters, count=16)
    assert spurious["sides"]["top"]["relative_rms"] < 1e-12
    assert spurious["sides"]["left"]["relative_rms"] == pytest.approx(0.6)
    assert spurious["worst_relative_rms"] == pytest.approx(0.6)

    partially_fixed = static_crack_problem(
        domain=problem.domain,
        material=problem.material,
        cracks=problem.cracks,
        conditions=(
            displacement_bc("base", "bottom", (0.0, 0.0)),
            displacement_bc("roller", "left", (0.0, None)),
            traction_bc("load", "top", (0.0, 1e6)),
        ),
        name="roller",
    )
    sides = outer_traction_audit(Uniform(0.6), partially_fixed, parameters, count=16)["sides"]
    assert "bottom" not in sides
    assert sides["left"]["components"] == [1]
    assert sides["left"]["relative_rms"] < 1e-12
    assert sides["right"]["relative_rms"] == pytest.approx(0.6)


def test_midline_projection_preserves_opening_and_rejects_shear():
    from dataclasses import replace

    base = two_collinear_cracks_domain_problem(_material(), remote_stress=1e6)
    problem = replace(base, metadata={**base.metadata, "mirror_y": True})
    model = FiniteDomainVectorNetwork(problem, displacement_scale=1e-3, hidden_layers=(8,))
    points = torch.tensor([[2., 1e-5], [2., -1e-5]], dtype=torch.float64)
    raw = model._raw_displacement(points)
    torch.testing.assert_close(raw[0], raw[1] * raw.new_tensor([1., -1.]))
    assert abs(float(raw[0, 1].detach())) > 1e-12
    altered = (traction_bc("top", "top", (1., 1e6)), *problem.conditions[1:])
    with pytest.raises(ValueError, match="paired normal"):
        FiniteDomainVectorNetwork(replace(problem, conditions=altered), displacement_scale=1e-3)


def test_interaction_state_removes_only_rigid_gauge_and_preserves_mode_ii():
    from agentfem_learning.neural_fields.xdem.finite_domain_solver import _material_parameters
    from agentfem_learning.neural_fields.xdem.vector_reference import TorchVectorFractureField

    problem = center_crack_domain_problem(_material(), remote_stress=1e6)
    network = FiniteDomainVectorNetwork(problem, displacement_scale=1e-3, hidden_layers=(8,))
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.tip_amplitudes[:, 1] = 0.4
        network.gauge_values[-1] = 0.1
    field = TorchVectorFractureField(
        network, _material_parameters(problem), dtype=torch.float64, device=torch.device("cpu")
    )
    points = np.array([[0.4, 0.2], [0.9, -0.3]])
    stress, gradient = field.interaction_state(points)
    difference = field.displacement_gradient(points) - gradient
    assert np.linalg.norm(difference) > 1e-4
    np.testing.assert_allclose(difference + difference.transpose(0, 2, 1), 0, atol=1e-15)
    np.testing.assert_allclose(stress, field.stress(points), rtol=1e-10, atol=1e-5)
    plan = tip_integration_plan(problem.cracks, bounds=problem.domain.bounds)

    def extract():
        return stress_intensity_reports(
            field, cracks=problem.cracks, material=problem.material, plan=plan
        ).report("main:end").k_ii

    before = extract()
    assert abs(before) > 1.0
    network.gauge_values[-1] = -0.1
    assert extract() == pytest.approx(before, rel=1e-12)


def test_westergaard_boundary_field_is_serializable_and_two_sheeted():
    problem = center_crack_exact_solution_problem(
        _material(),
        half_crack_length=1.0,
        half_width=4.0,
        half_height=3.0,
        remote_stress=2.0e6,
    )
    condition = problem.conditions[0]
    assert condition.field.family == "westergaard_center_crack_displacement"
    restored = problem_from_spec(
        finite_domain_spec(problem, domain_samples=128, boundary_samples=16)
    )
    assert restored.summary() == problem.summary()

    network = FiniteDomainVectorNetwork(
        problem,
        displacement_scale=2.0e6 * 8.0 / 210.0e9,
        hidden_layers=(8,),
    )
    epsilon = 1.0e-7
    traces = torch.tensor(
        ((0.0, epsilon), (0.0, -epsilon), (2.0, 0.0), (-2.0, 0.0)),
        dtype=torch.float64,
    )
    exact = network._spatial_field(traces)
    assert exact[0, 0] == pytest.approx(0.0, abs=1.0e-18)
    assert exact[0, 1].item() == pytest.approx(-exact[1, 1].item(), rel=1.0e-8)
    assert exact[0, 1] > 0.0
    assert exact[2, 0].item() == pytest.approx(-exact[3, 0].item(), rel=1.0e-12)
    assert exact[2, 1] == pytest.approx(0.0, abs=1.0e-18)

    boundary = torch.tensor(
        ((-4.0, 1.0), (4.0, -1.0), (1.0, 3.0), (-1.0, -3.0)),
        dtype=torch.float64,
    )
    assert torch.allclose(
        network(boundary),
        network._spatial_field(boundary),
        rtol=1.0e-12,
        atol=1.0e-14,
    )


def test_westergaard_extended_patch_test_accepts_both_tip_extractors(tmp_path):
    problem = center_crack_exact_solution_problem(
        _material(),
        half_crack_length=1.0,
        half_width=12.0,
        half_height=12.0,
        remote_stress=2.0e6,
    )
    result = XDEMFiniteDomainStep(
        finite_domain_spec(problem, domain_samples=512, boundary_samples=32),
        options=ReferenceTrainingOptions(
            adam_epochs=2,
            lbfgs_steps=0,
            hidden_layers=(8,),
            seed=2026,
        ),
        output=tmp_path,
    ).solve_result()

    benchmark = result.metadata["published_benchmark"]
    assert benchmark["status"] == "accepted"
    assert len(benchmark["tips"]) == 2
    assert all(max(item["relative_errors"]) < 1.0e-3 for item in benchmark["tips"])
    assert all(
        item["accepted"] for item in benchmark["solver_quality_checks"].values()
    )
    assert result.metadata["capability"]["validation_class"] == "extended_patch_test"


def test_published_crack_coordinate_is_segment_local_and_scale_invariant():
    material = _material()
    problem = center_crack_domain_problem(
        material,
        half_crack_length=1.0,
        half_width=4.0,
        half_height=4.0,
        remote_stress=1.0,
    )
    network = FiniteDomainVectorNetwork(
        problem,
        displacement_scale=1.0e-6,
        hidden_layers=(8,),
        crack_decay=8.0,
    )
    epsilon = 1.0e-8
    points = torch.tensor(
        (
            (0.0, epsilon),
            (0.0, -epsilon),
            (1.25, epsilon),
            (-1.25, -epsilon),
            (1.0, epsilon),
        ),
        dtype=torch.float64,
    )
    coordinate = network.published_crack_coordinates(points)[:, 0]

    assert coordinate[0] == pytest.approx(1.0, rel=1.0e-6)
    assert coordinate[1] == pytest.approx(-1.0, rel=1.0e-6)
    assert coordinate[2:] == pytest.approx(0.0, abs=0.0)

    scaled = center_crack_domain_problem(
        material,
        half_crack_length=10.0,
        half_width=40.0,
        half_height=40.0,
        remote_stress=1.0,
    )
    scaled_network = FiniteDomainVectorNetwork(
        scaled,
        displacement_scale=1.0e-6,
        hidden_layers=(8,),
        crack_decay=8.0,
    )
    sample = torch.tensor(((0.35, 0.2),), dtype=torch.float64)
    assert torch.allclose(
        network.published_crack_coordinates(sample),
        scaled_network.published_crack_coordinates(10.0 * sample),
        atol=1.0e-14,
        rtol=1.0e-13,
    )

    face = torch.tensor(((0.25, 0.0),), dtype=torch.float64, requires_grad=True)
    bounded = network.bounded_sheet_coordinates(face)[:, 0]
    normal_derivative = torch.autograd.grad(bounded.sum(), face)[0][0, 1]
    assert normal_derivative == pytest.approx(0.0, abs=1.0e-14)


def test_riemann_sheet_coordinate_is_double_valued_only_on_finite_crack():
    material = _material()
    base = center_crack_domain_problem(
        material,
        half_crack_length=1.0,
        half_width=4.0,
        half_height=4.0,
        remote_stress=1.0,
    )
    problem = static_crack_problem(
        domain=base.domain,
        material=base.material,
        cracks=base.cracks,
        conditions=base.conditions,
        metadata={"neural_representation": "riemann_sheet_coordinate"},
    )
    network = FiniteDomainVectorNetwork(
        problem,
        displacement_scale=1.0e-6,
        hidden_layers=(8,),
    )
    epsilon = 1.0e-8
    points = torch.tensor(
        (
            (0.0, epsilon),
            (0.0, -epsilon),
            (2.0, epsilon),
            (2.0, -epsilon),
        ),
        dtype=torch.float64,
    )
    mapped = network.riemann_sheet_coordinates(points)

    assert mapped[0, 0] == pytest.approx(0.0, abs=1.0e-8)
    assert mapped[0, 1] == pytest.approx(1.0, rel=1.0e-7)
    assert mapped[1, 1] == pytest.approx(-1.0, rel=1.0e-7)
    assert mapped[2, 0] == pytest.approx(np.sqrt(3.0), rel=1.0e-7)
    assert mapped[3, 0] == pytest.approx(np.sqrt(3.0), rel=1.0e-7)
    assert mapped[2, 1].item() == pytest.approx(-mapped[3, 1].item(), rel=1.0e-7)
    assert abs(float(mapped[2, 1])) < 2.0e-8
    assert network.regular_network[0].in_features == 4

    special = torch.tensor(
        ((-1.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 0.25)),
        dtype=torch.float64,
        requires_grad=True,
    )
    special_mapped = network.riemann_sheet_coordinates(special)
    gradient = torch.autograd.grad(special_mapped.sum(), special)[0]
    assert torch.all(torch.isfinite(special_mapped))
    assert torch.all(torch.isfinite(gradient))


def test_published_crack_coordinate_supports_multiple_oriented_segments():
    problem = static_crack_problem(
        domain=rectangular_domain((-4.0, 4.0, -4.0, 4.0)),
        material=_material(),
        cracks=fracture.crack_set(
            fracture.segment("horizontal", start=(-1.0, -1.0), end=(1.0, -1.0)),
            fracture.segment("diagonal", start=(-1.0, 0.0), end=(1.0, 2.0)),
        ),
        conditions=(
            displacement_bc("fixed", "left", (0.0, 0.0)),
            traction_bc("pull", "right", (1.0, 0.0)),
        ),
        metadata={"neural_representation": "published_crack_coordinate"},
    )
    network = FiniteDomainVectorNetwork(
        problem,
        displacement_scale=1.0e-6,
        hidden_layers=(8,),
    )
    diagonal = problem.cracks.crack("diagonal")
    center = 0.5 * (
        np.asarray(diagonal.start, dtype=float)
        + np.asarray(diagonal.end, dtype=float)
    )
    normal = np.asarray(diagonal.normal, dtype=float)
    points = torch.tensor(
        np.vstack((center + 1.0e-8 * normal, center - 1.0e-8 * normal)),
        dtype=torch.float64,
    )
    values = network.published_crack_coordinates(points)

    assert values.shape == (2, 2)
    assert values[0, 1] == pytest.approx(1.0, rel=1.0e-6)
    assert values[1, 1] == pytest.approx(-1.0, rel=1.0e-6)
    assert network.regular_network[0].in_features == 4


def test_xvem_public_problem_has_exact_spatial_boundary_and_one_active_tip():
    problem = xvem_mixed_mode_domain_problem()
    spec = finite_domain_spec(problem, domain_samples=128, boundary_samples=16)
    restored = problem_from_spec(spec)
    network = FiniteDomainVectorNetwork(
        restored,
        displacement_scale=1.0e-4,
        hidden_layers=(8,),
    )

    assert problem.tip_ids == ("main:start", "main:end")
    assert problem.active_tip_ids == ("main:end",)
    assert len(spec.representations[0].enrichments) == 1
    assert network.has_hard_spatial_boundary is True
    assert network.has_hard_point_gauge is False
    assert np.allclose(
        (
            network.tip_amplitudes.detach() * network.tip_sif_scales[:, None]
        ).numpy(),
        0.0,
    )

    edge = torch.linspace(-1.0, 1.0, 17, dtype=torch.float64)
    points = torch.cat(
        (
            torch.stack((torch.full_like(edge, -1.0), edge), dim=1),
            torch.stack((torch.full_like(edge, 1.0), edge), dim=1),
            torch.stack((edge, torch.full_like(edge, -1.0)), dim=1),
            torch.stack((edge, torch.full_like(edge, 1.0)), dim=1),
        ),
        dim=0,
    )
    actual = network(points)
    expected = network._spatial_field(points)
    assert torch.allclose(actual, expected, atol=1.0e-14, rtol=1.0e-13)


def test_xvem_public_patch_test_accepts_mixed_mode_sif(tmp_path):
    problem = xvem_mixed_mode_domain_problem()
    result = XDEMFiniteDomainStep(
        finite_domain_spec(problem, domain_samples=512, boundary_samples=32),
        options=ReferenceTrainingOptions(
            adam_epochs=100,
            lbfgs_steps=2,
            hidden_layers=(24, 24),
            learning_rate=1.0e-3,
            seed=2026,
        ),
        output=tmp_path,
    ).solve_result()

    benchmark = result.metadata["published_benchmark"]
    assert benchmark["status"] == "accepted"
    assert benchmark["tips"][0]["tip_id"] == "main:end"
    assert max(benchmark["tips"][0]["relative_errors"]) < 0.05
    assert result.metadata["capability"]["validation_class"] == "extended_patch_test"
    assert result.metadata["tip_enrichment"]["active_tip_ids"] == ("main:end",)
    claims = {item.name: item for item in result.verification.claims}
    assert claims["published_benchmark_acceptance"].status == "passed"
    assert benchmark["solver_quality_checks"]["energy_refinement"]["maximum"] == 0.03

    from agentfem import provenance

    from agentfem_learning.neural_fields.xdem import review_finite_domain

    path = tmp_path / "result.json"
    seal = provenance.verify_manifest(path).seal_id
    # The exact interior lifting does not optimize a free solution. Its tip
    # checks pass but it must not acquire a verified solver status by replay.
    assert result.verification.converged is False
    with pytest.raises(ValueError, match="verified finite-domain"):
        review_finite_domain(path, expected_seal=seal)
    with pytest.raises(ValueError, match="seal"):
        review_finite_domain(path, expected_seal=None)
    saved = result.artifacts["paraview_discontinuous"]
    saved.write_bytes(saved.read_bytes() + b" ")
    with pytest.raises(ValueError, match="seal"):
        review_finite_domain(path, expected_seal=seal)

class _LocalWilliamsField:
    """Manufactured disjoint tip neighborhoods for extractor verification."""

    def __init__(self, cracks, material, targets):
        self.cracks = cracks
        self.material = material
        self.targets = dict(targets)
        self.fields = {
            tip.tip_id: fracture.WilliamsField2D(
                tip,
                material,
                k_i=self.targets[tip.tip_id][0],
                k_ii=self.targets[tip.tip_id][1],
            )
            for tip in cracks.tips
        }

    def _evaluate(self, points, method):
        coordinates = np.asarray(points, dtype=float)
        tip_points = np.asarray([tip.point for tip in self.cracks.tips])
        selected = np.argmin(
            np.linalg.norm(coordinates[:, None, :] - tip_points[None, :, :], axis=2),
            axis=1,
        )
        sample = getattr(next(iter(self.fields.values())), method)(coordinates[:1])
        values = np.empty((len(coordinates), *sample.shape[1:]), dtype=float)
        for index, tip in enumerate(self.cracks.tips):
            mask = selected == index
            if np.any(mask):
                values[mask] = getattr(self.fields[tip.tip_id], method)(coordinates[mask])
        return values

    def displacement(self, points, *, side=None):
        del side
        return self._evaluate(points, "displacement")

    def displacement_gradient(self, points, *, side=None):
        del side
        return self._evaluate(points, "displacement_gradient")

    def stress(self, points, *, side=None):
        del side
        return self._evaluate(points, "stress")


def test_crack_opening_extrapolation_recovers_exact_mixed_mode_tips():
    cracks = _two_cracks()
    material = _material()
    targets = {
        "lower:start": (2.0e6, -0.5e6),
        "lower:end": (1.5e6, 0.25e6),
        "upper:start": (1.25e6, 0.75e6),
        "upper:end": (2.25e6, -0.25e6),
    }
    plan = tip_integration_plan(
        cracks,
        bounds=(-3.0, 3.0, -2.0, 2.0),
        radius_fractions=(0.2, 0.3, 0.4),
    )
    reports = crack_opening_sif_reports(
        _LocalWilliamsField(cracks, material, targets),
        cracks=cracks,
        material=material,
        plan=plan,
    )

    assert tuple(item.tip_id for item in reports) == tuple(targets)
    for report in reports:
        assert (report.k_i, report.k_ii) == pytest.approx(
            targets[report.tip_id], rel=2.0e-5
        )
        assert report.path_variation < 2.0e-5


def test_crack_opening_extrapolation_removes_finite_center_crack_correction():
    radii = np.asarray((0.05, 0.1, 0.15), dtype=float)
    expected = 2.5e6
    finite_radius = expected * np.sqrt(1.0 - radii / 2.0)
    report = CrackOpeningSIFReport2D(
        tip_id="main:end",
        radii=tuple(radii),
        k_i_by_radius=tuple(finite_radius),
        k_ii_by_radius=(0.0, 0.0, 0.0),
    )

    assert report.k_i == pytest.approx(expected, rel=8.0e-4)
    assert report.k_ii == pytest.approx(0.0, abs=1.0e-12)
    assert report.path_variation < 2.0e-4


def test_multi_crack_report_extracts_every_tip_with_stable_identity():
    cracks = _two_cracks()
    material = _material()
    targets = {
        "lower:start": (1.0e6, 0.1e6),
        "lower:end": (1.2e6, -0.2e6),
        "upper:start": (0.8e6, 0.3e6),
        "upper:end": (1.5e6, 0.4e6),
    }
    plan = tip_integration_plan(
        cracks,
        bounds=(-3.0, 3.0, -2.0, 2.0),
        radial_count=20,
        angular_count=80,
        relative_path_tolerance=0.02,
    )
    collection = stress_intensity_reports(
        _LocalWilliamsField(cracks, material, targets),
        cracks=cracks,
        material=material,
        plan=plan,
        metadata={"evidence": "manufactured_disjoint_tip_neighborhoods"},
    )

    assert collection.status == "accepted"
    assert tuple(item.tip_id for item in collection.reports) == tuple(targets)
    for tip_id, (expected_i, expected_ii) in targets.items():
        report = collection.report(tip_id)
        assert report.k_i == pytest.approx(expected_i, rel=3.0e-3)
        assert report.k_ii == pytest.approx(expected_ii, rel=3.0e-3)
        assert report.path_variation < 0.02
        assert len(report.integration_radii) == 3


def test_tip_plan_rejects_stale_crack_identity():
    cracks = _two_cracks()
    plan = tip_integration_plan(cracks, bounds=(-3.0, 3.0, -2.0, 2.0))
    changed = fracture.crack_set(fracture.segment("main", start=(-1.0, 0.0), end=(1.0, 0.0)))
    with pytest.raises(ValueError, match="different crack set"):
        stress_intensity_reports(
            _LocalWilliamsField(
                changed,
                _material(),
                {
                    "main:start": (1.0, 0.0),
                    "main:end": (1.0, 0.0),
                },
            ),
            cracks=changed,
            material=_material(),
            plan=plan,
        )


def test_finite_domain_solver_runs_two_cracks_and_returns_four_tip_reports(tmp_path):
    problem = static_crack_problem(
        domain=rectangular_domain((-3.0, 3.0, -2.0, 2.0)),
        material=_material(),
        cracks=_two_cracks(),
        conditions=(
            displacement_bc("fixed_left", "left", (0.0, 0.0)),
            traction_bc("pull_right", "right", (1.0e6, 0.0)),
        ),
    )
    spec = finite_domain_spec(problem, domain_samples=128, boundary_samples=16)
    outcome = train_finite_domain(
        spec,
        ReferenceTrainingOptions(
            adam_epochs=3,
            lbfgs_steps=0,
            hidden_layers=(8,),
            seed=31,
        ),
    )

    assert np.all(np.isfinite(outcome.losses))
    assert len(outcome.stress_intensity.reports) == 4
    assert set(outcome.crack_trace_id) == {"lower", "upper"}
    assert outcome.displacement.shape[1] == 2
    assert outcome.stress.shape[1:] == (2, 2)
    paraview = outcome.write_paraview(tmp_path / "direct_discontinuous.vtu")
    text = paraview.read_text(encoding="utf-8")
    assert 'Name="Displacement"' in text
    assert 'Name="CrackSide"' in text
    assert 'NumberOfComponents="3"' in text

    expected = "xdem_finite_domain_lefm_neural_field"
    if not any(item.name == expected for item in step_providers()):
        extensions.load_extension("agentfem-learning.xdem")
    model = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_strain")
    )
    step = model.step(
        target=spec,
        epochs=2,
        lbfgs_steps=0,
        hidden_layers=(8,),
        output=tmp_path,
        seed=32,
    )
    result = step.solve_result()

    assert result.metadata["capability"]["supports_multiple_cracks"] is True
    assert len(result.metadata["stress_intensity"]["reports"]) == 4
    assert (tmp_path / "finite_domain_field.npz").is_file()
    assert (tmp_path / "stress_intensity.json").is_file()
    assert (tmp_path / "finite_domain_discontinuous.vtu").is_file()
    assert result.artifacts["paraview_discontinuous"].suffix == ".vtu"


def test_two_crack_mapping_against_independent_elliptic_integrals():
    # Crack intervals [-b,-a] and [a,b]; normalize by sqrt(pi * half_length).
    # Integrate directly instead of reusing the tabulated target or solver.
    a, b = 1., 3.
    t, weights = np.polynomial.legendre.leggauss(64)
    r = np.sqrt(a*a + (b*b-a*a)*np.sin((t+1)*np.pi/4)**2)
    c = (weights @ r) / (weights @ (1/r))
    inner = (c-a*a)/np.sqrt(a*(b*b-a*a))
    outer = (b*b-c)/np.sqrt(b*(b*b-a*a))
    expected = two_collinear_cracks_reference().expected
    for tip in ("left:end", "right:start"):
        assert expected[tip][0] == pytest.approx(inner, abs=5e-6)
    for tip in ("left:start", "right:end"):
        assert expected[tip][0] == pytest.approx(outer, abs=5e-6)


@pytest.mark.parametrize("left,right,spacing", [(1, 1, 2), (1, 0.75, 2), (0.75, 1, 2), (1, 1.25, 1.5), (2, 0.5, 4)])
def test_closure_moments_match_independent_elliptic_integrals(left, right, spacing):
    # Eq. (27) of doi:10.1093/jom/ufab023; SciPy uses the squared modulus.
    special = pytest.importorskip("scipy.special")
    tips = np.array([spacing + right, spacing - right, -spacing + left, -spacing - left])
    a, b, c, d = tips
    distance = (a - c) * (b - d)
    m = (a - b) * (c - d) / distance
    constant = (c * d + a * b - distance * special.ellipe(m) / special.ellipk(m)) / 2
    ref = collinear_pair_reference(left, right, spacing)
    keys = ["right:end", "right:start", "left:end", "left:start"]
    for name, t in zip(keys, tips, strict=True):
        derivative = abs(np.prod(t - tips[tips != t]))
        factor = abs(t*t - tips.sum()*t/2 + constant) * np.sqrt(2 / derivative / min(left,right))
        assert ref.expected[name] == pytest.approx((factor, 0), abs=1e-11)
    assert ref.summary() == collinear_pair_reference(2*left, 2*right, 2*spacing).summary()
    problem = two_collinear_cracks_domain_problem(
        _material(), half_crack_length=left, right_half_crack_length=right,
        half_center_spacing=spacing, remote_stress=2.5,
    )
    assert problem.metadata["reference_scale"] == pytest.approx(2.5 * np.sqrt(np.pi * min(left, right)))
    if left == right:
        assert ref.expected["left:start"] == ref.expected["right:end"]
        for k, target in two_collinear_cracks_reference().expected.items():
            assert ref.expected[k] == pytest.approx(target, abs=5e-6)
    else:
        assert problem.metadata["reference"]["key"] == ref.key


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf, 3, 3.2])
def test_collinear_pair_rejects_invalid_or_touching_geometry(bad):
    with pytest.raises(ValueError):
        collinear_pair_reference(1, bad, 2)
    with pytest.raises(ValueError):
        two_collinear_cracks_domain_problem(_material(), right_half_crack_length=bad)


def test_published_two_crack_reference_requires_all_four_tips():
    cracks = fracture.crack_set(
        fracture.segment("left", start=(-3.0, 0.0), end=(-1.0, 0.0)),
        fracture.segment("right", start=(1.0, 0.0), end=(3.0, 0.0)),
    )
    material = _material()
    reference = two_collinear_cracks_reference()
    targets = dict(reference.expected)
    plan = tip_integration_plan(
        cracks,
        bounds=(-8.0, 8.0, -6.0, 6.0),
        relative_path_tolerance=0.02,
    )
    reports = stress_intensity_reports(
        _LocalWilliamsField(cracks, material, targets),
        cracks=cracks,
        material=material,
        plan=plan,
    )
    comparison = reference.compare(reports)
    assert comparison["status"] == "accepted"
    assert len(comparison["tips"]) == 4


def test_published_sif_rejects_uniform_prediction_within_per_tip_tolerance():
    from types import SimpleNamespace

    reference = two_collinear_cracks_reference()
    rows = [
        SimpleNamespace(tip_id=name, k_i=1.04, k_ii=0, path_variation=0, status="accepted")
        for name in reference.expected
    ]
    reports = SimpleNamespace(
        reports=rows, report=lambda tip_id: next(r for r in rows if r.tip_id == tip_id)
    )
    result = reference.compare(reports)
    assert all(t["accepted"] for t in result["tips"])
    assert not result["ordering"]["preserved"]
    assert result["status"] == "failed"
    for row in rows:
        row.k_i = reference.expected[row.tip_id][0]
    result = reference.compare(reports)
    assert result["status"] == "accepted"
    assert result["ordering"]["minimum_gap_ratio"] == pytest.approx(1)


def test_published_sif_cannot_ignore_extra_tips_or_nan_second_mode():
    from types import SimpleNamespace

    reference = two_collinear_cracks_reference()
    rows = [
        SimpleNamespace(tip_id=name, k_i=value[0], k_ii=value[1], path_variation=0.0, status="accepted")
        for name, value in reference.expected.items()
    ]
    reports = SimpleNamespace(
        reports=rows, report=lambda tip_id: next(r for r in rows if r.tip_id == tip_id)
    )
    rows.append(SimpleNamespace(tip_id="other:start"))
    with pytest.raises(ValueError, match="active tips"):
        reference.compare(reports)
    rows.pop()
    rows[0].k_ii = float("nan")
    with pytest.raises(ValueError, match="Invalid SIF"):
        reference.compare(reports)
