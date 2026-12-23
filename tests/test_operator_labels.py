# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Source labels belong to the scientific problem, not to the checkpoint writer."""

import os
from dataclasses import replace

import numpy as np
import pytest
from agentfem import datasets, learning

from agentfem_learning.neural_operators.neuraloperator import (
    GINOTrainingOptions,
    NeuralOperatorTrainingOptions,
    load_predictor,
    train_gino,
    train_operator,
)

BEFORE = ("mises", "P1", "points")
AFTER = ("P1", "points", "mises")


def problem(arch):
    point = arch == "gino"
    cloud = np.stack(np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4)), axis=-1)
    shape = (1, 16) if point else (1, 4, 4)

    def field(name, role, metadata):
        return learning.FieldEncoding(
            name,
            role,
            "Pa",
            shape=shape,
            metadata=metadata,
            representation="point_samples" if point else "structured_grid",
            mesh_policy="registered_mesh_family" if point else "mesh_independent_coordinates",
        )

    source = field("load", "input", {})
    target = field("stress", "output", {"processing": BEFORE})
    spec = learning.NeuralOperatorSpec(
        architecture=arch,
        inputs=(source,),
        outputs=(target,),
        parameter_inputs=("width",),
        boundary_encoding="fixed left",
    )

    def cases(start):
        width = np.arange(start, start + 4) / 10 + 1
        loads = np.arange(1, 65, dtype=float).reshape(4, *shape) * start
        return datasets.ScientificFieldDataset(
            case_ids=tuple(f"w{x}" for x in width),
            fields={"load": loads, "stress": loads + 0.1},
            encodings=(source, target),
            coordinates={"nodes": cloud.reshape(1, 16, 2) * width[:, None, None]}
            if point
            else {},
            parameters={"width": width},
            metadata={
                "coordinate_system": "cartesian",
                "coordinate_unit": "m",
                "parameter_units": {"width": "m"},
            },
        )

    common = {
        "epochs": 1,
        "hidden_channels": 4,
        "n_modes": (2, 2),
        "device": "cpu",
        "batch_size": 2,
    }
    if point:
        opts = GINOTrainingOptions(
            **common,
            coordinate_unit="m",
            input_geometry="nodes",
            latent_shape=(4, 4),
            input_radius=1.2,
            output_radius=1.2,
            n_layers=1,
        )
    else:
        opts = NeuralOperatorTrainingOptions(**common, n_layers=1)
    return spec, cases(1), cases(6), cases(11), (train_gino if point else train_operator), opts


@pytest.mark.parametrize("arch", ["gino", "fno", "tfno"])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_same_name_shape_and_unit_different_invariant_order(arch, index):
    spec, train, val, test, fit, opts = problem(arch)
    data = [train, val, test]
    wrong = replace(spec.outputs[0], metadata={"processing": AFTER})
    data[index] = replace(data[index], encodings=(spec.inputs[0], wrong))
    with pytest.raises(ValueError, match="stress.*metadata"):
        fit(spec, data[0], opts, validation_dataset=data[1], test_dataset=data[2])


@pytest.mark.parametrize("arch", ["gino", "fno"])
@pytest.mark.parametrize("unit", [None, "1", "mm", "", True])
def test_parameter_units_are_part_of_operator_inputs(arch, unit):
    spec, train, val, test, fit, opts = problem(arch)
    test = replace(test, metadata={**test.metadata, "parameter_units": {"width": unit}})
    with pytest.raises(ValueError, match="unit"):
        fit(spec, train, opts, validation_dataset=val, test_dataset=test)


@pytest.mark.parametrize("arch", ["gino", "fno"])
def test_operator_identity_survives_json_and_cannot_be_reassigned_at_export(arch, tmp_path):
    spec, train, val, _, fit, opts = problem(arch)
    val = replace(
        val,
        encodings=(
            spec.inputs[0],
            replace(spec.outputs[0], metadata={"processing": list(BEFORE)}),
        ),
    )
    units = {"parameter_space": {"parameters": [{"name": "width", "unit": "m"}]}}
    campaign = {**val.metadata, "campaign_sampling": units}
    del campaign["parameter_units"]
    val = replace(val, metadata=campaign)
    result = fit(spec, train, opts, validation_dataset=val)
    changed = replace(spec, boundary_encoding="fixed right")
    export = tmp_path / "weights"
    with pytest.raises(ValueError, match="specification"):
        result.write(export, specification=changed, dataset=train)
    fake = replace(train, fields={**train.fields, "stress": train.fields["stress"] + 1})
    with pytest.raises(ValueError, match="dataset"):
        result.write(export, specification=spec, dataset=fake)
    assert not export.exists()
    paths = result.write(export, specification=spec, dataset=train)
    restored = load_predictor(paths["model_state"], device="cpu")
    record = restored.record
    source = record["data_quality"]["source_contract"]
    assert source["parameter_units"] == {"width": "m"}
    assert source["dataset_fingerprint"] == train.fingerprint
    assert source["coordinate_unit"] == "m"
    assert record["specification"]["outputs"][0]["metadata"]["processing"] == BEFORE
    import torch

    changed = dict(record["specification"], boundary_encoding="different fixture")
    torch.save({**record, "specification": changed}, tmp_path / "swapped.pt")
    with pytest.raises(ValueError, match="specification"):
        load_predictor(tmp_path / "swapped.pt")
    # A legacy artifact has no verification of the new relationship. Loading
    # it for raw prediction must not retroactively manufacture that evidence.
    older = dict(record["data_quality"])
    del older["source_contract"]
    torch.save({**record, "data_quality": older}, tmp_path / "prior.pt")
    prior = load_predictor(tmp_path / "prior.pt")
    assert "source_contract" not in prior.record["data_quality"]
    result.validation_dataset.fields["stress"][0] += 1.0
    with pytest.raises(ValueError, match="validation dataset"):
        result.write(export, specification=spec, dataset=train)
    spec.outputs[0].metadata["processing"] = AFTER
    with pytest.raises(ValueError, match="specification"):
        result.write(export, specification=spec, dataset=train)


def test_fno_explicit_campaign_conflict_and_coordinate_drift():
    spec, train, val, _, fit, opts = problem("fno")
    wrong = {"parameter_space": {"parameters": [{"name": "width", "unit": "mm"}]}}
    for extra in (
        {"campaign_sampling": wrong},
        {"coordinate_unit": "mm"},
        {"coordinate_system": "cylindrical"},
    ):
        bad = replace(val, metadata={**val.metadata, **extra})
        with pytest.raises(ValueError, match="unit|coordinate"):
            fit(spec, train, opts, validation_dataset=bad)


def test_processing_and_units_survive_persistence_merge_and_correction(tmp_path):
    from agentfem_learning.neural_operators import (
        merge_operator_datasets,
        paired_field_differences,
    )

    _, a, b, _, _, _ = problem("gino")
    base = {**a.metadata, "scientific_contract": {"fixture": "fixed-left"}}
    a = replace(a, metadata=base)
    b = replace(b, metadata=base)
    fields = datasets.ScientificFieldDataset.read(a.write(tmp_path))
    assert fields.fingerprint == a.fingerprint
    merged = merge_operator_datasets(fields, b)
    assert merged.case_count == 8
    delta = paired_field_differences(a, fields, assumption="persistence check")
    assert delta.metadata["parameter_units"] == {"width": "m"}
    np.testing.assert_array_equal(delta.fields["delta_stress"], 0)
    with pytest.raises(ValueError, match="units"):
        merge_operator_datasets(
            fields, replace(b, metadata={**base, "parameter_units": {"width": "mm"}})
        )
    wrong = {**b.encodings[-1], "metadata": {"processing": AFTER}}
    with pytest.raises(ValueError, match="encodings"):
        merge_operator_datasets(fields, replace(b, encodings=(b.encodings[0], wrong)))


def test_manufactured_bending_distinguishes_recovery_orders(monkeypatch):
    import importlib
    from pathlib import Path

    pytest.importorskip("dolfinx")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples" / "structural_transfer")
    )
    bending = importlib.import_module("recovery_order")
    assert bending.observable(BEFORE) != bending.observable(AFTER)
    odd, components = bending.compare(5)
    aligned, _ = bending.compare(10)
    # Keep the numerical FE checks on earlier cores too. Never silently use
    # a different error implementation for a reported result.
    for values, exact in ((components, True), (odd, False), (aligned, True)):
        residual = np.max(np.abs(values - bending.REFERENCE)) / np.max(bending.REFERENCE)
        assert (residual < 1e-8) if exact else (residual > 1e-4)
    if not callable(getattr(learning, "sampled_field_errors", None)):
        assert os.getenv("AGENTFEM_REQUIRE_FIELD_KIT") != "1", "Missing paired field scorer"
        with pytest.raises(RuntimeError, match="learning.sampled_field_errors"):
            bending.errors(odd)
        return
    assert bending.errors(components)["max_over_peak"] < 1e-8
    assert bending.errors(odd)["max_over_peak"] > 1e-4
    assert bending.errors(aligned)["max_over_peak"] < 1e-8
