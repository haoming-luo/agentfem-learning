"""Construct learnable fine-minus-coarse fields on registered probes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from agentfem import datasets
from agentfem.provenance import content_fingerprint

from ..reduced import KernelFieldRegressor, PODBasis
from ._contracts import declared_units


def _contract(data):
    return {
        "encodings": data.encodings,
        "coordinates": {k: v.shape[1:] for k, v in data.coordinates.items()},
        "parameters": {k: v.shape[1:] for k, v in data.parameters.items()},
        "family": data.metadata.get("family"),
        **declared_units(data, data.parameters),
    }


def _coarse_source(data):
    if not isinstance(data, datasets.ScientificFieldDataset):
        raise TypeError("Expected a coarse field dataset.")
    if data.masks:
        raise ValueError("Masked coarse fields require explicit alignment.")
    inputs = data.metadata.get("campaign_scientific_inputs")
    if inputs is not None and (not inputs.get("complete") or not inputs.get("fingerprint")):
        raise ValueError("Incomplete coarse Campaign identity.")
    return content_fingerprint(
        {
            "layout": _contract(data),
            "problem": data.metadata.get("scientific_contract"),
            "source": inputs,
        }
    )


def paired_field_differences(coarse, fine, *, assumption: str):
    """Pair a fine subset by exact parameter tuples, independent of case order.

    Inputs and coordinates must match at every anchor. The caller confirms
    that the same physical experiment and probe convention were used. This
    function does not interpolate, align meshes or infer physical equivalence.
    """
    if not isinstance(assumption, str) or not assumption.strip():
        raise ValueError("Document the shared physical problem and probe convention.")
    if not all(isinstance(d, datasets.ScientificFieldDataset) for d in (coarse, fine)):
        raise TypeError("Expected two ScientificFieldDataset instances.")
    if not coarse.parameters or set(coarse.parameters) != set(fine.parameters):
        raise ValueError("Require the same nonempty parameter schema.")
    if coarse.masks or fine.masks:
        raise ValueError("Masked fields require explicit alignment before pairing.")
    if (
        content_fingerprint(coarse.encodings) != content_fingerprint(fine.encodings)
        or set(coarse.coordinates) != set(fine.coordinates)
    ):
        raise ValueError("Field encodings or coordinate names do not match.")
    for key in ("family", "coordinate_system", "coordinate_unit"):
        if coarse.metadata.get(key) != fine.metadata.get(key):
            raise ValueError(f"Different {key} metadata.")
    if content_fingerprint(_contract(coarse)) != content_fingerprint(_contract(fine)):
        raise ValueError("Different probe layout or parameter units.")
    names = sorted(coarse.parameters)
    for name in names:
        a, b = coarse.parameters[name], fine.parameters[name]
        if a.shape[1:] != b.shape[1:] or not a.size or not b.size:
            raise ValueError(f"Parameter shape mismatch for {name}.")

    def keys(data):
        if any(
            v.dtype.kind not in "iuf" or not np.isfinite(v).all()
            for v in data.parameters.values()
        ):
            raise ValueError("Pairing requires finite real parameter values.")
        result = [
            tuple(tuple(data.parameters[k][i].reshape(-1).tolist()) for k in names)
            for i in range(data.case_count)
        ]
        if len(set(result)) != len(result):
            raise ValueError("Ambiguous duplicate parameter tuples.")
        return result

    lookup = {key: i for i, key in enumerate(keys(coarse))}
    anchors = keys(fine)
    if not all(key in lookup for key in anchors):
        raise ValueError("Fine anchors must be a subset of the coarse parameter design.")
    index = [lookup[key] for key in anchors]
    for left, right, labels in (
        (coarse.coordinates, fine.coordinates, coarse.coordinates),
        (coarse.fields, fine.fields, coarse.input_names),
    ):
        for key in labels:
            if not np.array_equal(left[key][index], right[key]):
                raise ValueError(f"Unaligned coordinates or inputs: {key}.")
    fields = {k: fine.fields[k] for k in fine.input_names}
    encodings = []
    for item in fine.encodings:
        key = item["name"]
        if key not in fine.output_names:
            encodings.append(item)
            continue
        label = "delta_" + key
        a, b = coarse.fields[key][index], fine.fields[key]
        if a.shape != b.shape or label in fields:
            raise ValueError(f"Ambiguous residual field {label}.")
        fields[label] = b.astype(np.result_type(a, b, np.float64)) - a
        encodings.append({**item, "name": label})
    return datasets.ScientificFieldDataset(
        name=f"{fine.name}_correction",
        case_ids=fine.case_ids,
        encodings=tuple(encodings),
        fields=fields,
        parameters=fine.parameters,
        coordinates=fine.coordinates,
        case_metadata=tuple(
            {"coarse_case": coarse.case_ids[i], "fine_case": fine.case_ids[j]}
            for j, i in enumerate(index)
        ),
        metadata={
            **({"family": fine.metadata["family"]} if "family" in fine.metadata else {}),
            **declared_units(fine, fine.parameters),
            "operation": "fine_minus_coarse",
            "assumption": assumption,
            "coarse_fingerprint": coarse.fingerprint,
            "fine_fingerprint": fine.fingerprint,
        },
    )


@dataclass(frozen=True, eq=False)
class CoarseFieldCorrector:
    """Fit a residual model on paired fields; each new query requires a coarse solution.

    Coarse snapshots determine a POD feature space; only paired examples
    contribute targets. No mesh interpolation or new solve is performed.
    """

    feature: str
    scale: float
    basis: PODBasis
    _model: KernelFieldRegressor
    _source: str
    _pairs: str

    @classmethod
    def fit(
        cls, coarse, fine, *, feature, scale, rank, length_scale, regularization, assumption
    ):
        """Scale is one positive physical magnitude per feature component."""
        source = _coarse_source(coarse)
        delta = paired_field_differences(coarse, fine, assumption=assumption)
        if feature not in coarse.output_names:
            raise ValueError("Use an observed coarse output as the feature.")
        if (
            isinstance(scale, (bool, np.bool_))
            or not isinstance(scale, (int, float, np.integer, np.floating))
            or not np.isfinite(float(scale))
            or scale <= 0
        ):
            raise ValueError("Use a finite positive physical feature scale.")
        lookup = {key: i for i, key in enumerate(coarse.case_ids)}
        anchors = [lookup[item["coarse_case"]] for item in delta.case_metadata]
        values = coarse.fields[feature]
        basis = PODBasis.fit(values, rank=rank)
        x = basis.encode(values[anchors]) / np.sqrt(basis.mean.size) / float(scale)
        model = KernelFieldRegressor.fit(
            x,
            {k: delta.fields["delta_" + k] for k in fine.output_names},
            length_scale=length_scale,
            regularization=regularization,
        )
        return cls(feature, float(scale), basis, model, source, delta.fingerprint)

    def _features(self, coarse):
        if _coarse_source(coarse) != self._source:
            raise ValueError("Coarse problem, solver identity, units or layout changed.")
        encoded = self.basis.encode(coarse.fields[self.feature])
        return encoded / np.sqrt(self.basis.mean.size) / self.scale

    def label_weights(self, coarse):
        """Weights on paired residuals in fine-row order at fixed coarse fields.

        Not a sensitivity to changes of the coarse solver or POD features.
        """
        return self._model.label_weights(self._features(coarse))

    def __call__(self, coarse):
        """Return corrected fields in coarse case order; never count these as pure inference."""
        shifts = self._model(self._features(coarse))
        result = {}
        for key, shift in shifts.items():
            values = coarse.fields[key]
            if values.shape != shift.shape or values.dtype.kind not in "iuf":
                raise ValueError("Expected aligned real coarse fields.")
            result[key] = values + shift
            if not np.isfinite(result[key]).all():
                raise ValueError("Non-finite corrected fields.")
        return result

    def summary(self):
        info = {
            "kind": "coarse_field_correction",
            "requires_coarse_solution": True,
            "feature": self.feature,
            "scale": self.scale,
            "basis": self.basis.summary(),
            "fit": self._model.summary(),
            "coarse_source": self._source,
            "paired_fields": self._pairs,
        }
        return {**info, "fingerprint": content_fingerprint(info)}
