# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Check core field declarations and pin their meaning across operator exports."""

from collections.abc import Mapping

from agentfem.provenance import content_fingerprint


def checked_encoding(item, dataset):
    """Resolution may change. The meaning of a channel must not."""
    actual = dataset.encoding(item.name)
    expected = item.summary()
    for key in ("role", "unit", "representation", "geometry_encoding", "mesh_policy"):
        if actual.get(key) != expected[key]:
            raise ValueError(
                f"Dataset field {item.name!r} disagrees with the specification for {key!r}."
            )
    if tuple(actual.get("components") or ()) != tuple(item.components or ()):
        raise ValueError(f"Field {item.name!r} component order differs from the specification.")
    # Tuples round-trip through ScientificFieldDataset JSON as lists. Processing
    # order, by contrast, must be preserved, even if units and shapes agree.
    metadata = actual.get("metadata", {})
    if not isinstance(metadata, Mapping) or content_fingerprint(
        metadata
    ) != content_fingerprint(expected["metadata"]):
        raise ValueError(f"Field {item.name!r} metadata differs from the specification.")
    return actual


def _label(value, key):
    if value is not None and (
        not isinstance(value, str) or not value.strip() or value != value.strip()
    ):
        raise ValueError(f"Invalid {key}: expected trimmed text or an unknown value.")
    return value


def declared_units(data, names):
    return metadata_units(data.metadata, names)


def metadata_units(meta, names):
    """Resolve units for model inputs without reading an array or running a case."""
    units = meta.get("parameter_units", {})
    if not isinstance(units, Mapping):
        raise TypeError("Expected named parameter units.")
    campaign = meta.get("campaign_sampling", {})
    if not isinstance(campaign, Mapping):
        raise TypeError("Invalid Campaign metadata for parameter units.")
    space = campaign.get("parameter_space", {})
    if not isinstance(space, Mapping):
        raise TypeError("Invalid Campaign parameter space for units.")
    rows = space.get("parameters", ())
    if not isinstance(rows, (tuple, list)):
        raise TypeError("Invalid Campaign parameter units.")
    inferred = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("name"), str):
            raise TypeError("Invalid Campaign parameter units.")
        name = row["name"]
        if name not in names:
            continue
        if name in inferred:
            raise ValueError(f"Ambiguous Campaign unit for parameter {name!r}.")
        inferred[name] = _label(row.get("unit"), "parameter unit")

    selected = {}
    for name in names:
        unit = _label(units.get(name), "parameter unit")
        candidate = inferred.get(name)
        if unit is not None and candidate is not None and unit != candidate:
            raise ValueError(f"Conflicting units for parameter {name!r}.")
        selected[name] = unit if unit is not None else candidate
    return {
        "parameter_units": selected,
        "coordinate_system": _label(meta.get("coordinate_system"), "coordinate system"),
        "coordinate_unit": _label(meta.get("coordinate_unit"), "coordinate unit"),
    }


def source_contract(specification, dataset, *partitions):
    units = declared_units(dataset, specification.parameter_inputs)
    for part in partitions:
        if part is None:
            continue
        actual = declared_units(part, specification.parameter_inputs)
        for key, value in units.items():
            if actual[key] != value:
                raise ValueError(f"Operator {key} changed between partitions.")
    return {
        "specification_fingerprint": content_fingerprint(specification.summary()),
        "dataset_fingerprint": dataset.fingerprint,
        **units,
    }


def check_identity(source, declaration, fingerprint):
    if not isinstance(source, Mapping) or (
        source.get("specification_fingerprint") != content_fingerprint(declaration)
    ):
        raise ValueError("Operator specification changed after training began.")
    if source.get("dataset_fingerprint") != fingerprint:
        raise ValueError("Operator dataset changed after training began.")


def check_export(outcome, specification, dataset):
    """Call before mkdir / torch.save or accepting a custom check's result."""
    quality = outcome.data_quality
    check_identity(quality["source_contract"], specification.summary(), dataset.fingerprint)
    splits = quality["partition_fingerprints"]
    for key, data in (
        ("training", outcome.training_dataset),
        ("validation", outcome.validation_dataset),
    ):
        if data is not dataset and splits[key] != data.fingerprint:
            raise ValueError(f"Operator {key} dataset changed after training.")
