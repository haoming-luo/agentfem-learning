"""Lower trusted AgentFEM Campaign fields into neural-operator datasets."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
from agentfem import datasets, learning

from ._contracts import declared_units, metadata_units


@dataclass(frozen=True)
class NeuralOperatorCampaignAdapter:
    """Bind one neural-operator contract to Campaign field extraction.

    The extractor remains problem-owned because only the scientific adapter
    knows how a solver result becomes the declared physical fields.  Campaign
    still owns accepted case identity and provenance; AgentFEM core owns field
    assembly; this companion validates the result against the operator spec.
    """

    specification: learning.NeuralOperatorSpec
    extract: Callable[[object, object], datasets.FieldCaseData | Mapping[str, object]]
    coordinate_names: tuple[str, ...] = ()
    name: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.specification, learning.NeuralOperatorSpec):
            raise TypeError("specification must be an AgentFEM NeuralOperatorSpec.")
        if not callable(self.extract):
            raise TypeError("extract must be callable.")
        coordinate_names = tuple(str(item).strip() for item in self.coordinate_names)
        if any(not item for item in coordinate_names):
            raise ValueError("coordinate_names must not contain empty names.")
        if len(set(coordinate_names)) != len(coordinate_names):
            raise ValueError("coordinate_names must be unique.")
        object.__setattr__(self, "coordinate_names", coordinate_names)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def scientific_contract(self) -> dict[str, object]:
        """Stable semantics used to reject incompatible later acquisitions."""

        record = {
            "kind": "neural_operator_campaign_fields",
            "operator_specification": self.specification.summary(),
            "coordinate_names": self.coordinate_names,
            "adapter_metadata": self.metadata,
        }
        return _json_safe(record)

    def assemble(
        self,
        report,
        *,
        allow_partial: bool = False,
        minimum_cases: int = 1,
        minimum_trust_level: str | None = None,
        quality: str | None = None,
    ) -> datasets.ScientificFieldDataset:
        """Create and validate one operator dataset from accepted Campaign cases."""

        assembler = datasets.FieldDatasetAssembler(
            encodings=(*self.specification.inputs, *self.specification.outputs),
            extract=self.extract,
            parameter_names=self.specification.parameter_inputs,
            name=self.name,
            metadata={
                **self.metadata,
                "scientific_contract": self.scientific_contract,
            },
        )
        dataset = report.require_field_dataset(
            assembler,
            allow_partial=allow_partial,
            minimum_cases=minimum_cases,
            minimum_trust_level=minimum_trust_level,
            quality=quality,
        )
        self.validate(dataset)
        return dataset

    def acquire(
        self,
        campaign,
        training,
        plan,
        *,
        fixed_parameters=None,
        reserved_values=(),
        output_directory=None,
        minimum_trust_level=None,
        quality=None,
        _reserve=None,
    ):
        """Buy a path or pool selection only after checking the training contract."""
        from .acquisition import CampaignAcquisitionPlan
        from .refinement import _append_acquisition, merge_parameter_path_acquisition

        self.validate(training)
        names = self.specification.parameter_inputs
        proposed = metadata_units(
            {
                **self.metadata,
                "campaign_sampling": {"parameter_space": campaign.parameter_space.summary()},
            },
            names,
        )
        if proposed != declared_units(training, names):
            raise ValueError("Campaign units or coordinates changed before acquisition.")
        gate = training.metadata.get("quality_gate", {})
        original = (gate.get("minimum_trust_level"), gate.get("quality"))
        if (minimum_trust_level, quality) == (None, None):
            minimum_trust_level, quality = original
        elif original != (None, None) and original != (minimum_trust_level, quality):
            raise ValueError("Acquisition must preserve the original training quality gate.")
        multidimensional = isinstance(plan, CampaignAcquisitionPlan)
        if multidimensional:
            if fixed_parameters is not None or tuple(reserved_values):
                raise ValueError("Declare fixed and reserved designs in the candidate pool.")
            receipt = plan.summary()
            if "context" in receipt and _reserve is None:
                raise ValueError("Use the original acquisition ledger to debit this plan.")
            if set(receipt["observed_ids"]) != set(training.case_ids):
                raise ValueError("Acquisition observed IDs differ from training data.")
            if receipt["training_fingerprint"] != training.fingerprint:
                raise ValueError("Bind the current training dataset when planning acquisition.")
            sampling = plan.sampling_plan(campaign.parameter_space)
        else:
            sampling = plan.sampling_plan(
                campaign.parameter_space, fixed_parameters=fixed_parameters
            )
        bound = campaign.plan(sampling)
        if set(training.case_ids).intersection(case.case_id for case in bound.cases):
            raise ValueError("Acquisition duplicates an existing training case.")
        case_ids = tuple(case.case_id for case in bound.cases)
        if multidimensional:
            if case_ids != plan.case_ids or campaign.name != receipt["campaign"]:
                raise ValueError("Selection does not belong to this Campaign.")
        else:
            reserved = np.asarray(tuple(reserved_values), dtype=float)
            if reserved.ndim != 1 or not np.isfinite(reserved).all():
                raise ValueError("Expected finite scalar reserved values.")
            for value in plan.values:
                if np.isclose(reserved, value, atol=1e-14, rtol=1e-14).any():
                    raise ValueError("Acquisition overlaps a reserved parameter value.")
        identity = training.metadata.get("campaign_scientific_inputs")
        if not identity or not identity.get("complete"):
            raise ValueError("Acquisition requires complete Campaign scientific inputs.")
        inspect = getattr(campaign, "input_manifest", None)
        if multidimensional and inspect is None:
            raise RuntimeError("Pool acquisition requires Campaign.input_manifest().")
        if inspect is not None and _json_safe(inspect()) != identity:
            raise ValueError("Campaign scientific inputs changed before acquisition.")
        if _reserve is not None:
            _reserve()
        report = campaign.run(bound, output_directory=output_directory)
        additions = self.assemble(
            report,
            minimum_cases=len(case_ids),
            minimum_trust_level=minimum_trust_level,
            quality=quality,
        )
        if identity != additions.metadata.get("campaign_scientific_inputs") or (
            inspect is not None and _json_safe(inspect()) != identity
        ):
            raise ValueError("Campaign scientific inputs changed during acquisition.")
        if tuple(additions.case_ids) != case_ids:
            raise ValueError("Acquired case identities differ from planned selection.")
        if multidimensional:
            if receipt["training_fingerprint"] != training.fingerprint:
                raise ValueError("Training data changed during acquisition.")
            return _append_acquisition(training, additions, plan)
        return merge_parameter_path_acquisition(training, additions, plan)

    def validate(self, dataset) -> None:
        """Fail early when a dataset no longer represents this operator."""

        if not isinstance(dataset, datasets.ScientificFieldDataset):
            raise TypeError("dataset must be a ScientificFieldDataset.")
        expected_encodings = _json_safe(
            [
                item.summary()
                for item in (*self.specification.inputs, *self.specification.outputs)
            ]
        )
        if _json_safe(list(dataset.encodings)) != expected_encodings:
            raise ValueError("Dataset fields do not match the neural-operator specification.")
        missing_coordinates = set(self.coordinate_names).difference(dataset.coordinates)
        if missing_coordinates:
            raise ValueError(
                "Dataset is missing declared operator coordinates: "
                f"{tuple(sorted(missing_coordinates))!r}."
            )
        if set(dataset.parameters) != set(self.specification.parameter_inputs):
            raise ValueError(
                "Dataset parameters must match NeuralOperatorSpec.parameter_inputs exactly."
            )
        if dataset.metadata.get("scientific_contract") != self.scientific_contract:
            raise ValueError("Dataset scientific contract does not match this adapter.")
        expected = {
            **self.metadata,
            "campaign_sampling": dataset.metadata.get("campaign_sampling", {}),
        }
        names = self.specification.parameter_inputs
        if declared_units(dataset, names) != metadata_units(expected, names):
            raise ValueError("Dataset units or coordinates do not match this adapter.")


def _json_safe(value):
    return json.loads(json.dumps(value, sort_keys=True))


__all__ = ["NeuralOperatorCampaignAdapter"]
