from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from agentfem import datasets, extensions, learning, models, provenance, studies
from agentfem.step_providers import step_providers

from agentfem_learning.neural_operators import apply_parameter_path_refinement
from agentfem_learning.neural_operators.neuraloperator import (
    GINOTrainingOptions,
    load_predictor,
    parameter_path_refinement_plan,
    parameter_path_reliability_check,
    train_gino,
)
from agentfem_learning.neural_operators.neuraloperator.checks import (
    OperatorCheckContext,
)
from agentfem_learning.neural_operators.neuraloperator.extension import extension


def _activate_extension():
    if any(item.name == "neuraloperator_geometry_operator" for item in step_providers()):
        return
    context = extensions.ExtensionContext(extension.spec)
    extension.register(context)
    context.commit()


def _encodings(point_count=16):
    source = learning.FieldEncoding(
        name="source",
        role="input",
        unit="W/m^3",
        representation="point_samples",
        shape=(1, point_count),
        mesh_policy="registered_mesh_family",
    )
    response = learning.FieldEncoding(
        name="temperature_rise",
        role="output",
        unit="K",
        representation="point_samples",
        shape=(1, point_count),
        mesh_policy="registered_mesh_family",
    )
    return source, response


def _dataset(scales, *, prefix, point_count=16):
    source_encoding, response_encoding = _encodings(point_count)
    side = round(point_count**0.5)
    base = np.stack(
        np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side), indexing="ij"),
        axis=-1,
    ).reshape(-1, 2)
    coordinates = np.asarray(
        [base * np.asarray([float(scale), 2.0 - 0.25 * float(scale)]) for scale in scales]
    )
    source = np.asarray(
        [
            (
                np.sin(np.pi * points[:, 0] / scale)
                * np.sin(np.pi * points[:, 1] / (2.0 - 0.25 * scale))
            )[None, :]
            for scale, points in zip(scales, coordinates, strict=True)
        ]
    )
    response = 2.0 * source
    return datasets.ScientificFieldDataset(
        case_ids=tuple(f"{prefix}-{index:03d}" for index in range(len(scales))),
        encodings=(source_encoding, response_encoding),
        fields={"source": source, "temperature_rise": response},
        parameters={"geometry_scale": np.asarray(scales)},
        coordinates={"nodes": coordinates, "queries": coordinates.copy()},
        name="registered_rectangle_family",
        metadata={
            "topology": "registered rectangular point family",
            "coordinate_system": "cartesian",
            "coordinate_unit": "1",
        },
    )


def _specification(point_count=16, *, parameter_inputs=()):
    source, response = _encodings(point_count)
    return learning.NeuralOperatorSpec(
        architecture="gino",
        inputs=(source,),
        outputs=(response,),
        boundary_encoding="explicit point coordinates",
        parameter_inputs=tuple(parameter_inputs),
        required_checks=("held_out_field_error", "geometry_transfer"),
    )


def _query_dataset(scales, *, prefix, output_side=5):
    dataset = _dataset(scales, prefix=prefix)
    base = np.stack(
        np.meshgrid(
            np.linspace(0.0, 1.0, output_side),
            np.linspace(0.0, 1.0, output_side),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 2)
    queries = np.asarray(
        [base * np.asarray([float(scale), 2.0 - 0.25 * float(scale)]) for scale in scales]
    )
    response = np.asarray(
        [
            (
                2.0
                * np.sin(np.pi * points[:, 0] / scale)
                * np.sin(np.pi * points[:, 1] / (2.0 - 0.25 * scale))
            )[None, :]
            for scale, points in zip(scales, queries, strict=True)
        ]
    )
    source_encoding = dataset.encodings[0]
    response_encoding = learning.FieldEncoding(
        name="temperature_rise",
        role="output",
        unit="K",
        representation="point_samples",
        shape=(1, output_side**2),
        mesh_policy="registered_mesh_family",
    )
    return datasets.ScientificFieldDataset(
        case_ids=dataset.case_ids,
        encodings=(source_encoding, response_encoding),
        fields={"source": dataset.fields["source"], "temperature_rise": response},
        coordinates={"nodes": dataset.coordinates["nodes"], "queries": queries},
        name="independent_output_query_family",
        metadata=dataset.metadata,
    )


def _options(**updates):
    values = {
        "input_geometry": "nodes",
        "output_queries": "queries",
        "latent_shape": (4, 4),
        "n_modes": (2, 2),
        "hidden_channels": 4,
        "n_layers": 1,
        "input_radius": 0.8,
        "output_radius": 0.8,
        "epochs": 2,
        "batch_size": 2,
        "patience": 2,
        "device": "cpu",
        "relative_l2_tolerance": 10.0,
        "seed": 17,
    }
    values.update(updates)
    return GINOTrainingOptions(**values)


def _parameter_path_context(errors):
    errors = np.asarray(errors, dtype=float)
    reference = np.ones((len(errors), 1, 4), dtype=float)
    prediction = reference * (1.0 + errors[:, None, None])
    dataset = SimpleNamespace(
        case_ids=tuple(f"radius-{value:.2f}" for value in np.linspace(0.1, 0.5, len(errors))),
        parameters={"hole_radius": np.linspace(0.1, 0.5, len(errors))},
    )
    return OperatorCheckContext(
        specification=object(),
        training_dataset=object(),
        validation_dataset=dataset,
        predictions={"stress": prediction},
        references={"stress": reference},
        metrics={},
    )


def test_parameter_path_check_accepts_smooth_held_out_errors():
    check = parameter_path_reliability_check(
        "hole_radius",
        output_tolerances={"stress": 0.10},
        maximum_spike_ratio=2.0,
    )
    claim = check.evaluate(_parameter_path_context([0.02, 0.03, 0.04, 0.03, 0.02]))

    assert claim.status == "passed"
    assert claim.evidence["worst_case_id"] == "radius-0.30"
    assert claim.evidence["output_relative_l2"]["stress"] == pytest.approx(
        [0.02, 0.03, 0.04, 0.03, 0.02]
    )
    assert check.summary()["metadata"]["parameter"] == "hole_radius"


def test_parameter_path_check_rejects_an_interior_error_spike():
    check = parameter_path_reliability_check(
        "hole_radius",
        output_tolerances={"stress": 0.10},
        maximum_spike_ratio=2.0,
    )
    claim = check.evaluate(_parameter_path_context([0.02, 0.025, 0.08, 0.025, 0.02]))

    assert claim.status == "failed"
    assert claim.evidence["spike_case_id"] == "radius-0.30"
    assert claim.evidence["maximum_spike_ratio"] > 3.0
    assert claim.actual[0] < 1.0
    assert claim.actual[1] > 1.0


def test_parameter_path_check_fails_closed_for_duplicate_coordinates():
    context = _parameter_path_context([0.01, 0.02, 0.03])
    context.validation_dataset.parameters["hole_radius"] = np.asarray([0.1, 0.1, 0.2])
    check = parameter_path_reliability_check("hole_radius")

    with pytest.raises(ValueError, match="must be unique"):
        check.evaluate(context)


def test_parameter_path_refinement_selects_diverse_failed_cases():
    check = parameter_path_reliability_check(
        "hole_radius",
        output_tolerances={"stress": 0.05},
        maximum_spike_ratio=2.0,
    )
    claim = check.evaluate(_parameter_path_context([0.01, 0.04, 0.10, 0.06, 0.01]))

    plan = parameter_path_refinement_plan(
        claim,
        existing_values=(0.1, 0.5),
        maximum_candidates=2,
    )

    assert plan.values[0] == pytest.approx(0.3)
    assert len(plan.values) == 2
    assert all(value not in {0.1, 0.5} for value in plan.values)
    assert plan.summary()["kind"] == "parameter_path_refinement_plan"


def test_parameter_path_refinement_is_empty_after_acceptance():
    check = parameter_path_reliability_check("hole_radius", maximum_relative_l2=0.20)
    claim = check.evaluate(_parameter_path_context([0.01, 0.02, 0.03]))

    plan = parameter_path_refinement_plan(claim)

    assert plan.values == ()
    assert plan.reason == "path_claim_not_failed"


def test_parameter_path_check_enters_gino_result_lifecycle(tmp_path):
    _activate_extension()
    training = _dataset([0.8, 1.0, 1.2], prefix="train-path")
    validation = _dataset([0.85, 0.90, 0.95], prefix="validation-path")
    source, response = _encodings()
    specification = learning.NeuralOperatorSpec(
        architecture="gino",
        inputs=(source,),
        outputs=(response,),
        boundary_encoding="explicit point coordinates",
        parameter_inputs=("geometry_scale",),
        required_checks=(
            "held_out_field_error",
            "geometry_transfer",
            "parameter_path_reliability",
        ),
    )
    check = parameter_path_reliability_check(
        "geometry_scale",
        output_tolerances={"temperature_rise": 10.0},
        maximum_spike_ratio=1.0e6,
    )
    model = models.create(
        study=studies.steady_heat_transfer(dimension=2),
        name="geometry_path_audit",
    )
    output = tmp_path / "path-audit"
    result = model.step(
        target=specification,
        dataset=training,
        validation_dataset=validation,
        input_geometry="nodes",
        output_queries="queries",
        latent_shape=(4, 4),
        n_modes=(2, 2),
        hidden_channels=4,
        n_layers=1,
        input_radius=0.8,
        output_radius=0.8,
        epochs=2,
        batch_size=2,
        patience=2,
        device="cpu",
        relative_l2_tolerance=10.0,
        check_evaluators=(check,),
        output=output,
    ).solve_result()

    claims = {item.name: item for item in result.verification.claims}
    assert claims["parameter_path_reliability"].status == "passed"
    assert claims["parameter_path_reliability"].evidence["parameter_values"] == [
        0.85,
        0.90,
        0.95,
    ]
    assert result.metadata["verification_coverage"]["missing"] == ()
    manifest = json.loads((output / "result.json").read_text(encoding="utf-8"))
    names = {item["name"] for item in manifest["verification"]["claims"]}
    assert "parameter_path_reliability" in names


def test_failed_path_plan_refines_retrains_and_rechecks_independent_cases():
    training = _dataset([0.8, 1.2], prefix="cycle-train")
    validation = _dataset([0.85, 0.90, 0.95, 1.00, 1.05], prefix="cycle-path")
    reference = validation.fields["temperature_rise"]
    synthetic_prediction = reference * np.asarray(
        [1.01, 1.04, 1.14, 1.08, 1.01]
    )[:, None, None]
    strict_check = parameter_path_reliability_check(
        "geometry_scale",
        output_tolerances={"temperature_rise": 0.05},
        maximum_spike_ratio=2.0,
    )
    failed = strict_check.evaluate(
        OperatorCheckContext(
            specification=_specification(parameter_inputs=("geometry_scale",)),
            training_dataset=training,
            validation_dataset=validation,
            predictions={"temperature_rise": synthetic_prediction},
            references={"temperature_rise": reference},
            metrics={},
        )
    )
    plan = parameter_path_refinement_plan(
        failed,
        existing_values=training.parameters["geometry_scale"],
        maximum_candidates=2,
    )
    refinement = apply_parameter_path_refinement(training, validation, plan)

    outcome = train_gino(
        _specification(parameter_inputs=("geometry_scale",)),
        refinement.training_dataset,
        _options(epochs=1),
        validation_dataset=refinement.validation_dataset,
    )
    permissive_check = parameter_path_reliability_check(
        "geometry_scale",
        output_tolerances={"temperature_rise": 10.0},
        maximum_spike_ratio=1.0e6,
    )
    rechecked = permissive_check.evaluate(
        OperatorCheckContext(
            specification=_specification(parameter_inputs=("geometry_scale",)),
            training_dataset=refinement.training_dataset,
            validation_dataset=refinement.validation_dataset,
            predictions=outcome.predictions,
            references=outcome.references,
            metrics=outcome.metrics,
        )
    )

    assert failed.status == "failed"
    assert len(refinement.added_case_ids) == 2
    assert set(outcome.train_case_ids).isdisjoint(outcome.validation_case_ids)
    assert rechecked.status == "passed"


def test_gino_trains_across_registered_geometries_and_reloads(tmp_path, monkeypatch):
    _activate_extension()
    training = _dataset([0.8, 0.9, 1.0, 1.1], prefix="train")
    validation = _dataset([0.85, 1.05], prefix="validation")
    test = _query_dataset([1.0], prefix="query-test")
    specification = _specification()
    output = tmp_path / "gino"
    model = models.create(
        study=studies.steady_heat_transfer(dimension=2),
        name="geometry_operator",
    )
    result = model.step(
        target=specification,
        dataset=training,
        validation_dataset=validation,
        test_dataset=test,
        input_geometry="nodes",
        output_queries="queries",
        latent_shape=(4, 4),
        n_modes=(2, 2),
        hidden_channels=4,
        n_layers=1,
        input_radius=0.8,
        output_radius=0.8,
        epochs=30,
        batch_size=2,
        patience=15,
        device="cpu",
        relative_l2_tolerance=10.0,
        seed=17,
        output=output,
    ).solve_result()

    assert result.metadata["capability"]["supports_geometry_varying_meshes"] is True
    assert result.metadata["geometry"]["batching"].startswith("exact_geometry_groups")
    claims = {claim.name: claim for claim in result.verification.claims}
    assert claims["independent_test_error"].actual == result.quantity(
        "test_maximum_case_relative_l2_error"
    )
    assert result.metadata["data_quality"]["partition_fingerprints"] == {
        "training": training.fingerprint,
        "validation": validation.fingerprint,
        "test": test.fingerprint,
    }
    assert result.quantity("training_geometry_count") == 4.0
    assert result.quantity("validation_geometry_count") == 2.0
    assert result.quantity("validation_relative_l2_error") >= 0.0
    assert result.quantity("validation_maximum_case_relative_l2_error") >= result.quantity(
        "validation_median_case_relative_l2_error"
    )
    assert result.quantity(
        "validation_temperature_rise_maximum_case_relative_l2_error"
    ) >= result.quantity("validation_temperature_rise_median_case_relative_l2_error")
    assert result.quantity("output_query_transfer_relative_l2_error") >= 0.0
    assert result.quantity("output_query_transfer_maximum_case_relative_l2_error") >= 0.0
    assert result.quantity("validation_permutation_relative_l2_error") < 5.0e-5
    claims = {claim.name: claim for claim in result.verification.claims}
    assert set(claims) == {
        "operator_dataset_integrity",
        "independent_test_error",
        "held_out_field_error",
        "geometry_transfer",
        "output_query_transfer",
        "permutation_equivariance",
    }
    assert claims["held_out_field_error"].observable == (
        "validation_maximum_case_relative_l2_error"
    )
    assert claims["held_out_field_error"].evidence["global_relative_l2_error"] == (
        result.quantity("validation_relative_l2_error")
    )
    assert claims["geometry_transfer"].observable == (
        "validation_maximum_case_relative_l2_error"
    )
    assert claims["output_query_transfer"].observable == (
        "output_query_transfer_maximum_case_relative_l2_error"
    )
    assert claims["permutation_equivariance"].status == "passed"
    assert claims["operator_dataset_integrity"].status == "passed"
    assert claims["operator_dataset_integrity"].evidence[
        "training_unique_input_count"
    ] == 4
    assert provenance.verify_manifest(output / "result.json").verified is True
    manifest = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert manifest["metadata"]["method"] == "gino"
    from copy import deepcopy

    from agentfem_learning.neural_operators.deployment import _check_training_record

    _check_training_record(manifest)
    for name in ("geometry_transfer", "output_query_transfer"):
        inconsistent = deepcopy(manifest)
        transfer = next(c for c in inconsistent["verification"]["claims"] if c["name"] == name)
        transfer["actual"] += 1.0
        with pytest.raises(ValueError, match="field evidence"):
            _check_training_record(inconsistent)
    inconsistent = deepcopy(manifest)
    transfer = next(
        c for c in inconsistent["verification"]["claims"] if c["name"] == "output_query_transfer"
    )
    transfer["actual"] *= 0.5
    next(
        q for q in inconsistent["quantity_records"] if q["name"] == transfer["observable"]
    )["value"] = transfer["actual"]
    with pytest.raises(ValueError, match="does not cover"):
        _check_training_record(inconsistent)
    legacy = deepcopy(manifest)
    legacy["verification"]["claims"] = [
        c for c in legacy["verification"]["claims"] if c["name"] != "independent_test_error"
    ]
    with pytest.raises(ValueError, match="not accepted"):
        _check_training_record(legacy)
    del legacy["metadata"]["data_quality"]["partition_fingerprints"]
    _check_training_record(legacy)
    metric = next(
        q for q in legacy["quantity_records"] if q["name"] == "test_maximum_case_relative_l2_error"
    )
    metric["value"] += 1
    with pytest.raises(ValueError, match="does not cover"):
        _check_training_record(legacy)
    held_out = np.load(output / "held_out_fields.npz")
    assert held_out["input_geometry"].shape == (2, 16, 2)
    assert held_out["output_queries"].shape == (2, 16, 2)

    import hashlib
    from unittest.mock import Mock

    import torch

    state_path = output / "operator_state.pt"
    read = Mock(wraps=torch.load)
    monkeypatch.setattr(torch, "load", read)
    rng = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="integrity"):
        load_predictor(state_path, expected_sha256="0" * 64)
    read.assert_not_called()
    predictor = load_predictor(state_path, expected_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest())
    read.assert_called_once()
    assert read.call_args.kwargs["weights_only"] is True
    assert torch.equal(rng, torch.random.get_rng_state())
    collapsed = validation.coordinates["queries"].copy()
    collapsed[:, -1] = collapsed[:, -2] + 1e-10
    with pytest.raises(ValueError, match="Distinct queries collapse"):
        predictor.predict(
            {"source": validation.fields["source"]},
            input_geometry=validation.coordinates["nodes"],
            output_queries=collapsed,
        )
    with pytest.raises(ValueError, match="real numeric"):
        predictor.predict(
            {"source": validation.fields["source"].astype(complex) + 1j},
            input_geometry=validation.coordinates["nodes"],
            output_queries=validation.coordinates["queries"],
        )
    with pytest.raises(ValueError, match="real numeric"):
        predictor.predict(
            {"source": validation.fields["source"]},
            input_geometry=validation.coordinates["nodes"].astype(complex) + 1j,
            output_queries=validation.coordinates["queries"],
        )
    with pytest.raises(ValueError, match="channel count"):
        predictor.predict(
            {"source": np.ones((2, 2, 16))},
            input_geometry=validation.coordinates["nodes"],
            output_queries=validation.coordinates["queries"],
        )
    predicted = predictor.predict(
        {"source": validation.fields["source"]},
        input_geometry=validation.coordinates["nodes"],
        output_queries=validation.coordinates["queries"],
    )
    assert predicted["temperature_rise"].shape == (2, 1, 16)
    assert np.isfinite(predicted["temperature_rise"]).all()
    for size in (1, 7, 16, 64):
        tiled = predictor.predict(
            {"source": validation.fields["source"]},
            input_geometry=validation.coordinates["nodes"],
            output_queries=validation.coordinates["queries"],
            query_batch_size=size,
        )
        np.testing.assert_allclose(
            tiled["temperature_rise"], predicted["temperature_rise"], rtol=1e-5, atol=1e-6
        )
    for size in (True, 0, 0.5):
        with pytest.raises(ValueError, match="query_batch_size"):
            predictor.predict({}, input_geometry=None, query_batch_size=size)
    with pytest.raises(ValueError, match="Distinct queries collapse"):
        predictor.predict(
            {"source": validation.fields["source"]},
            input_geometry=validation.coordinates["nodes"],
            output_queries=collapsed,
            query_batch_size=15,
        )

    if hasattr(learning, "FieldSignature"):
        from agentfem_learning.neural_operators import load_operator

        operator = load_operator(
            output / "result.json", domain=lambda q: (
                "query_batch_size" not in q and q["input_geometry"].shape == (2, 16, 2)
            ),
            expected_seal=manifest["provenance_seal"]["seal_id"],
        )
        tiled = operator.predict(
            {"source": validation.fields["source"]},
            input_geometry=validation.coordinates["nodes"],
            output_queries=validation.coordinates["queries"],
            output_shapes={"temperature_rise": (2, 1, 16)},
            query_batch_size=7,
        )
        np.testing.assert_allclose(
            tiled.outputs["temperature_rise"], predicted["temperature_rise"], rtol=1e-5, atol=1e-6
        )
        coordinates = tuple(
            learning.FieldEncoding(
                name, "coordinate", "1", components=("x", "y"),
                shape=(2, 16), representation="point_samples",
                mesh_policy="registered_mesh_family", metadata={"coordinate_system": "cartesian"},
            )
            for name in ("nodes", "queries")
        )
        problem = learning.FieldSignature(
            inputs=specification.inputs + coordinates, outputs=specification.outputs,
            layout="rectangle-v1",
        )
        bound = operator.bind(
            problem, boundary_encoding=specification.boundary_encoding, domain_revision="pair-v1"
        )
        physical = {
            "source": validation.fields["source"],
            **{k: v.swapaxes(1, 2) for k, v in validation.coordinates.items()},
        }
        np.testing.assert_allclose(bound(physical)["temperature_rise"], predicted["temperature_rise"])

    input_permutation = np.arange(16)[::-1]
    output_permutation = np.roll(np.arange(16), 5)
    permuted = predictor.predict(
        {"source": validation.fields["source"][:, :, input_permutation]},
        input_geometry=validation.coordinates["nodes"][:, input_permutation, :],
        output_queries=validation.coordinates["queries"][:, output_permutation, :],
    )["temperature_rise"]
    restored = np.empty_like(permuted)
    restored[:, :, output_permutation] = permuted
    assert restored == pytest.approx(predicted["temperature_rise"], abs=2.0e-5)


def test_gino_native_geometry_batch_and_fail_closed_contracts():
    dataset = _dataset([1.0] * 6, prefix="shared")
    validation = _dataset([1.1, 1.1], prefix="shared-validation")
    outcome = train_gino(
        _specification(parameter_inputs=("geometry_scale",)),
        dataset,
        _options(),
        validation_dataset=validation,
    )
    assert outcome.metrics["training_geometry_count"] == 1.0
    assert outcome.metrics["training_case_count"] == 6.0
    assert outcome.metrics["training_unique_operator_input_count"] == 1.0
    assert outcome.metrics["training_duplicate_operator_input_fraction"] == pytest.approx(
        5.0 / 6.0
    )
    assert outcome.data_quality["partition_policy"] == (
        "exact_input_groups_are_partition_atomic"
    )
    assert outcome.geometry_transfer is True

    with pytest.raises(ValueError, match="neighbor_backend='native'"):
        GINOTrainingOptions(neighbor_backend="open3d")

    with pytest.raises(ValueError, match="output_weighting_function"):
        GINOTrainingOptions(output_weighting_function="gaussian")

    weighted = train_gino(
        _specification(parameter_inputs=("geometry_scale",)),
        dataset,
        _options(
            epochs=1,
            output_weighting_function="half_cos",
            output_weighting_scale=0.75,
        ),
        validation_dataset=validation,
    )
    assert weighted.model_configuration["gno_weighting_function"] == "half_cos"
    assert weighted.geometry_configuration["output_weighting_scale"] == 0.75

    missing_coordinates = datasets.ScientificFieldDataset(
        case_ids=dataset.case_ids,
        encodings=dataset.encodings,
        fields=dataset.fields,
    )
    with pytest.raises(ValueError, match="missing coordinate arrays"):
        train_gino(_specification(), missing_coordinates, _options(epochs=1))

    masked = datasets.ScientificFieldDataset(
        case_ids=dataset.case_ids,
        encodings=dataset.encodings,
        fields=dataset.fields,
        coordinates=dataset.coordinates,
        masks={"source": np.ones((dataset.case_count, 16), dtype=bool)},
    )
    with pytest.raises(NotImplementedError, match="padded point clouds"):
        train_gino(_specification(), masked, _options(epochs=1))

    with pytest.raises(ValueError, match="without graph neighbors"):
        train_gino(
            _specification(),
            dataset,
            _options(
                epochs=1,
                latent_shape=(5, 5),
                input_radius=1.0e-6,
                output_radius=1.0e-6,
            ),
            validation_dataset=validation,
        )


def test_point_numbering_cannot_create_independent_geometry_or_test_evidence():
    from dataclasses import replace

    from agentfem_learning.neural_operators.neuraloperator.gino import (
        _coordinate_fingerprints,
        _geometry_groups,
    )

    train = _dataset([0.8, 1.0, 1.1], prefix="fit")
    val = _dataset([0.9, 1.2], prefix="validation")
    nodes, queries = val.coordinates["nodes"], val.coordinates["queries"]
    p, q = np.arange(16)[::-1], np.roll(np.arange(16), 3)
    permuted = replace(
        val, case_ids=("a", "b"),
        coordinates={"nodes": nodes[:, p], "queries": queries[:, q]},
        fields={
            "source": val.fields["source"][:, :, p],
            "temperature_rise": val.fields["temperature_rise"][:, :, q],
        },
    )
    assert _coordinate_fingerprints(nodes) == _coordinate_fingerprints(nodes[:, p])
    assert len(_geometry_groups(np.vstack([nodes, nodes[:, p]]), np.vstack([queries, queries]))) == 4
    with pytest.raises(ValueError, match="validation and test partitions share 2"):
        train_gino(
            _specification(), train, _options(epochs=1),
            validation_dataset=val, test_dataset=permuted,
        )
    with pytest.raises(ValueError, match="training and validation partitions share 2"):
        train_gino(_specification(), val, _options(epochs=1), validation_dataset=permuted)


def test_field_components_cannot_be_renamed_at_validation():
    from dataclasses import replace

    train = _dataset([0.8, 1.0, 1.1], prefix="fit")
    val = _dataset([0.9, 1.2], prefix="validation")
    bad = replace(
        val, encodings=tuple({**enc, "components": ["another"]} for enc in val.encodings)
    )
    with pytest.raises(ValueError, match="component order"):
        train_gino(_specification(), train, _options(epochs=1), validation_dataset=bad)


def test_collocated_queries_with_conflicting_labels_are_rejected():
    from dataclasses import replace

    train = _dataset([0.8, 1.0, 1.1], prefix="fit")
    points = train.coordinates["queries"].copy()
    points[:, 5] = points[:, 0]
    ambiguous = replace(train, coordinates={**train.coordinates, "queries": points})
    with pytest.raises(ValueError, match="Identical GINO queries"):
        train_gino(_specification(), ambiguous, _options(epochs=1))


def test_gino_detects_effective_replica_even_with_reordered_points():
    from dataclasses import replace

    train = _dataset([0.8, 1.0, 1.1], prefix="fit")
    val = _dataset([1.0], prefix="val")
    nodes = val.coordinates["nodes"].copy()
    nodes[:, -1, 0] += 1e-10
    val = replace(
        val, coordinates={"nodes": nodes[:, ::-1], "queries": val.coordinates["queries"]},
        fields={**val.fields, "source": val.fields["source"][:, :, ::-1]},
    )
    with pytest.raises(ValueError, match="collision after normalization at float32"):
        train_gino(_specification(), train, _options(epochs=1), validation_dataset=val)
    # A different load gives a new input, but no new geometry at float32.
    val = replace(val, fields={k: 2 * v for k, v in val.fields.items()})
    outcome = train_gino(_specification(), train, _options(epochs=1), validation_dataset=val)
    assert not outcome.geometry_transfer
    assert outcome.data_quality["model_inputs"]["dtype"] == "float32"


def test_gino_refuses_query_collapse_in_test():
    from dataclasses import replace

    train = _dataset([0.8, 1.0, 1.1], prefix="fit")
    val = _dataset([0.95], prefix="val")
    test = _dataset([0.85], prefix="test")
    complex_test = replace(
        test, fields={**test.fields, "temperature_rise": test.fields["temperature_rise"] + 1j}
    )
    with pytest.raises(ValueError, match="real numeric"):
        train_gino(
            _specification(), train, _options(epochs=1),
            validation_dataset=val, test_dataset=complex_test,
        )
    queries = test.coordinates["queries"].copy()
    queries[:, -1] = queries[:, -2] + 1e-10
    test = replace(test, coordinates={**test.coordinates, "queries": queries})
    with pytest.raises(ValueError, match="Distinct queries collapse"):
        train_gino(
            _specification(), train, _options(epochs=1),
            validation_dataset=val, test_dataset=test,
        )


def test_reordered_queries_are_not_new_queries_even_with_new_loads():
    from dataclasses import replace

    train = _dataset([0.8, 1.0, 1.1], prefix="fit")
    val = _dataset([0.9, 1.2], prefix="validation")
    test = _dataset([1.0], prefix="test")
    test = replace(
        test,
        coordinates={k: v[:, ::-1] for k, v in test.coordinates.items()},
        fields={k: 2 * v[:, :, ::-1] for k, v in test.fields.items()},
    )
    outcome = train_gino(
        _specification(), train, _options(epochs=1), validation_dataset=val, test_dataset=test
    )
    assert not outcome.output_query_transfer


def test_gino_automatic_split_keeps_duplicate_inputs_partition_atomic():
    dataset = _dataset([0.8, 0.8, 1.0, 1.0, 1.2, 1.2], prefix="replica")
    outcome = train_gino(
        _specification(parameter_inputs=("geometry_scale",)),
        dataset,
        _options(validation_fraction=1.0 / 3.0, epochs=1),
    )

    assert set(outcome.train_case_ids).isdisjoint(outcome.validation_case_ids)
    train_scales = {
        float(dataset.parameters["geometry_scale"][dataset.case_ids.index(case_id)])
        for case_id in outcome.train_case_ids
    }
    validation_scales = {
        float(dataset.parameters["geometry_scale"][dataset.case_ids.index(case_id)])
        for case_id in outcome.validation_case_ids
    }
    assert train_scales.isdisjoint(validation_scales)
    assert outcome.metrics["training_unique_operator_input_count"] == 2.0
    assert outcome.metrics["validation_unique_operator_input_count"] == 1.0


def test_gino_training_shape_is_not_a_query_transfer():
    train = _query_dataset([0.8, 1.2], prefix="train", output_side=5)
    with pytest.raises(ValueError, match="temperature_rise.*training shape"):
        train_gino(_specification(), train, _options(epochs=1))


def test_registered_mean_uses_only_training_points_and_survives_reload(tmp_path):
    from dataclasses import replace

    import torch

    def aligned(scales, label):
        data = _dataset(scales, prefix=label)
        q = np.repeat(data.coordinates["queries"][:1], len(scales), axis=0)
        y = q[:, :, 1] * 100 + np.asarray(scales)[:, None]
        q[1] = q[1, ::-1]
        y[1] = y[1, ::-1]
        return replace(data, fields={**data.fields, "temperature_rise": y[:, None]},
                       coordinates={**data.coordinates, "queries": q})

    training = aligned([1.0, 0.9, 1.1], "train")
    validation = aligned([1.2, 0.8], "dev")
    # Keep exactly the same query set; only input geometry changes.
    queries = training.coordinates["queries"][:2].copy()
    validation = replace(validation, coordinates={**validation.coordinates, "queries": queries},
                         fields={**validation.fields, "temperature_rise":
                                 (queries[:, :, 1] * 100 + np.array([1.2, 0.8])[:, None])[:, None]})
    spec = _specification()
    opts = _options(output_centering="registered")
    run = train_gino(spec, training, opts, validation_dataset=validation)
    stats = run.output_statistics
    np.testing.assert_allclose(stats.offsets(queries)[:, :, 0], queries[:, :, 1] * 100 + 1)
    np.testing.assert_allclose(stats.scale, np.std([1., .9, 1.1]))
    assert run.geometry_transfer and not run.output_query_transfer
    run.write(tmp_path, specification=spec, dataset=training)
    checkpoint = tmp_path / "operator_state.pt"
    restored = load_predictor(checkpoint)
    x = {"source": validation.fields["source"]}
    nodes = validation.coordinates["nodes"]
    y = restored.predict(x, input_geometry=nodes, output_queries=queries)
    expected = run.predictions["temperature_rise"]
    np.testing.assert_allclose(y["temperature_rise"], expected)
    z = restored.predict(x, input_geometry=nodes, output_queries=queries[:, ::-1])
    np.testing.assert_allclose(z["temperature_rise"][:, :, ::-1], expected, atol=1e-5)
    wrong = queries.copy()
    wrong[1, 0, 0] += 1.e-10
    with pytest.raises(ValueError, match="registered query coordinates"):
        restored.predict(x, input_geometry=nodes, output_queries=wrong)
    with pytest.raises(ValueError, match="complete registered"):
        restored.predict(x, input_geometry=nodes, output_queries=queries[:, :-1])
    state = torch.load(checkpoint, weights_only=True)
    state["output_statistics"]["registered_queries"].reverse()
    torch.save(state, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="distinct, sorted"):
        load_predictor(tmp_path / "bad.pt")


def test_registered_mean_never_guesses_correspondence():
    from dataclasses import replace

    from agentfem_learning.neural_operators.neuraloperator.gino import _PointStatistics

    with pytest.raises(ValueError, match="output_centering"):
        _options(output_centering="automatic")
    with pytest.raises(ValueError, match="distinct"):
        _PointStatistics.fit(np.zeros((2, 3, 1)), registered_queries=np.ones((2, 3, 2)))
    train = _dataset([0.8, 1.2], prefix="train")
    val = _dataset([0.9, 1.1], prefix="validation")
    opts = _options(output_centering="registered")
    with pytest.raises(ValueError, match="one output query set"):
        train_gino(_specification(), train, opts, validation_dataset=val)
    spec = replace(_specification(), required_checks=("output_query_transfer",))
    with pytest.raises(ValueError, match="cannot support"):
        train_gino(spec, train, opts, validation_dataset=val)


def test_gino_rejects_contradictory_duplicate_operator_labels():
    dataset = _dataset([1.0, 1.0, 1.2, 1.2], prefix="conflict")
    fields = {name: np.asarray(values).copy() for name, values in dataset.fields.items()}
    fields["temperature_rise"][1] *= 1.2
    conflicting = datasets.ScientificFieldDataset(
        case_ids=dataset.case_ids,
        encodings=dataset.encodings,
        fields=fields,
        parameters=dataset.parameters,
        coordinates=dataset.coordinates,
        name=dataset.name,
        metadata=dataset.metadata,
    )

    with pytest.raises(ValueError, match="contradictory outputs"):
        train_gino(
            _specification(parameter_inputs=("geometry_scale",)),
            conflicting,
            _options(epochs=1),
        )


def test_gino_rejects_exact_input_leakage_across_explicit_partitions():
    training = _dataset([0.8, 1.0], prefix="train-leak")
    validation = _dataset([1.0, 1.2], prefix="validation-leak")

    with pytest.raises(ValueError, match="share 1 exact declared operator input"):
        train_gino(
            _specification(parameter_inputs=("geometry_scale",)),
            training,
            _options(epochs=1),
            validation_dataset=validation,
        )
