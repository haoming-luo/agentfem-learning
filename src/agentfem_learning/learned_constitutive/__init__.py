# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional learned-constitutive runtimes for AgentFEM."""

from .artifacts import (
    MODEL_BUNDLE_SCHEMA,
    MODEL_BUNDLE_SCHEMA_VERSION,
    ModelBundle,
    ModelBundleError,
    load_model_bundle,
)
from .calibration import (
    CalibrationCheck,
    CalibrationEvidenceReport,
    evaluate_calibration_evidence,
)
from .comparison import compare_histories
from .experimental import (
    ExperimentalUniaxialHistory,
    prefix_uniaxial_history,
    read_uniaxial_csv,
    simplify_uniaxial_history,
    truncate_to_strain_domain,
    uniaxial_cycle_metrics,
    uniaxial_stress_free_path,
    uniaxial_stress_metrics,
    validate_sample_partitions,
)
from .registry import (
    ArchitectureRegistryError,
    register_architecture,
    registered_architectures,
)


def __getattr__(name):
    # Data-only reviews must not initialize the core mechanics stack (UFL/MPI).
    if name in {
        "LearnedMaterialHistory",
        "run_small_strain_material_histories",
        "run_small_strain_material_history",
    }:
        from . import history

        return getattr(history, name)
    if name in {"TORCH_CONSTITUTIVE_PROVIDER", "TorchConstitutiveProvider"}:
        from . import provider

        return getattr(provider, name)
    raise AttributeError(name)


__all__ = [
    "MODEL_BUNDLE_SCHEMA",
    "MODEL_BUNDLE_SCHEMA_VERSION",
    "TORCH_CONSTITUTIVE_PROVIDER",
    "ArchitectureRegistryError",
    "CalibrationCheck",
    "CalibrationEvidenceReport",
    "ExperimentalUniaxialHistory",
    "LearnedMaterialHistory",
    "ModelBundle",
    "ModelBundleError",
    "TorchConstitutiveProvider",
    "compare_histories",
    "evaluate_calibration_evidence",
    "load_model_bundle",
    "prefix_uniaxial_history",
    "read_uniaxial_csv",
    "register_architecture",
    "registered_architectures",
    "run_small_strain_material_histories",
    "run_small_strain_material_history",
    "simplify_uniaxial_history",
    "truncate_to_strain_domain",
    "uniaxial_cycle_metrics",
    "uniaxial_stress_free_path",
    "uniaxial_stress_metrics",
    "validate_sample_partitions",
]
