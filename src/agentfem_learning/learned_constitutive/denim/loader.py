# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""DENIM model-bundle loader registered with the generic provider."""

from __future__ import annotations

from hashlib import sha256

from ..artifacts import ModelBundleError
from .adapter import DenimMaterial
from .architecture import DENIM


def load_denim_v1(bundle, runtime):
    manifest = bundle.manifest
    options = dict(manifest.get("architecture", {}))
    keys = {
        "channels",
        "hidden",
        "isotropic_neurons",
        "direction_iterations",
        "bisection_iterations",
    }
    if set(options) != keys or any(type(v) is not int or v < 1 for v in options.values()):
        raise ModelBundleError("Expected positive integer DENIM v1 architecture controls.")
    channels = options["channels"]
    torch, _, dtype = runtime.resolve()
    try:
        from safetensors.torch import load
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is required. Install agentfem-learning[constitutive]."
        ) from exc
    # Bind the digest to the actual decoded bytes, even after bundle inspection.
    payload = bundle.weights_path.read_bytes()
    if sha256(payload).hexdigest() != bundle.weights_sha256:
        raise ModelBundleError("DENIM weights changed after bundle verification.")
    state = load(payload)
    for key, value in state.items():
        if value.dtype not in (torch.float32, torch.float64) or not torch.isfinite(value).all():
            raise ModelBundleError(f"Invalid DENIM weight: {key}.")
    # Copy directly into the requested precision: loading into a default
    # float32 module and then promoting it loses float64 checkpoint bits.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        law = DENIM(
            channels=channels, hidden=options["hidden"], neurons=options["isotropic_neurons"]
        ).to(dtype=dtype)
    try:
        law.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ModelBundleError(f"Incompatible DENIM weights: {exc}") from exc
    if any(not torch.isfinite(v).all() for v in law.state_dict().values()):
        raise ModelBundleError("DENIM weights overflow the selected runtime precision.")
    tangent = str(dict(manifest["capabilities"]).get("tangent", "none"))
    return DenimMaterial(
        bundle=bundle,
        law=law,
        runtime=runtime,
        channels=channels,
        tangent_mode=tangent,
        name=str(manifest["model_name"]),
    )


__all__ = ["load_denim_v1"]
