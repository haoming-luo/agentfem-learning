"""Maintained function-to-function learning providers."""

from .acquisition import CampaignAcquisitionPlan, campaign_acquisition_plan
from .campaign_adapter import NeuralOperatorCampaignAdapter
from .correction import CoarseFieldCorrector, paired_field_differences
from .data_quality import (
    OperatorDatasetAudit,
    audit_operator_dataset,
    grouped_validation_indices,
    operator_audit_metrics,
    require_consistent_operator_labels,
    require_independent_operator_partitions,
)
from .deployment import DeployedOperator, load_operator
from .disagreement import (
    OperatorEnsembleDisagreement,
    operator_ensemble_disagreement,
)
from .refinement import (
    ParameterPathAcquisitionPlan,
    ParameterPathDatasetAcquisition,
    ParameterPathDatasetRefinement,
    ParameterPathRefinementPlan,
    apply_parameter_path_refinement,
    merge_operator_datasets,
    merge_parameter_path_acquisition,
    parameter_candidate_acquisition_plan,
)

__all__ = [
    "CampaignAcquisitionPlan",
    "CoarseFieldCorrector",
    "DeployedOperator",
    "NeuralOperatorCampaignAdapter",
    "OperatorDatasetAudit",
    "OperatorEnsembleDisagreement",
    "ParameterPathAcquisitionPlan",
    "ParameterPathDatasetAcquisition",
    "ParameterPathDatasetRefinement",
    "ParameterPathRefinementPlan",
    "apply_parameter_path_refinement",
    "audit_operator_dataset",
    "campaign_acquisition_plan",
    "grouped_validation_indices",
    "load_operator",
    "merge_operator_datasets",
    "merge_parameter_path_acquisition",
    "operator_audit_metrics",
    "operator_ensemble_disagreement",
    "paired_field_differences",
    "parameter_candidate_acquisition_plan",
    "require_consistent_operator_labels",
    "require_independent_operator_partitions",
]
