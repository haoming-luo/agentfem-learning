# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit AgentFEM extension for learned constitutive runtimes."""

from agentfem import extensions, learning

from agentfem_learning import __version__

from .provider import TORCH_CONSTITUTIVE_PROVIDER
from .registry import register_architecture, registered_architectures
from .torch_runtime import require_torch


def _load_reference(bundle, runtime):
    require_torch()
    from .denim.loader import load_denim_v1

    return load_denim_v1(bundle, runtime)


if "denim.v1" not in registered_architectures():
    register_architecture("denim.v1", _load_reference)


def _register(context: extensions.ExtensionContext) -> None:
    context.add_learned_constitutive_provider(
        learning.LearnedConstitutiveProvider(
            name=TORCH_CONSTITUTIVE_PROVIDER.name,
            version=__version__,
            factory=TORCH_CONSTITUTIVE_PROVIDER.create,
            # Snapshot explicit registrations at extension activation.
            architectures=registered_architectures(),
            capabilities=(
                "stress",
                "state",
                "batch",
                "energy",
                "diagnostics",
                "consistent_tangent",
            ),
        )
    )


extension = extensions.Extension(
    spec=extensions.ExtensionSpec(
        name="agentfem-learning.learned-constitutive",
        version=__version__,
        description="Offline, verified PyTorch constitutive model provider.",
        capabilities=(
            "learning.constitutive.small_strain",
            "learning.constitutive.batch",
            "learning.constitutive.autodiff_tangent",
            "learning.constitutive.denim_v1",
        ),
    ),
    register=_register,
)


__all__ = ["extension"]
