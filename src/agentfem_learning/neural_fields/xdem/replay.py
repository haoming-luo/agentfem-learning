"""Re-evaluate a sealed finite-domain field without training or model promotion."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from agentfem import provenance

from .finite_domain_solver import (
    FiniteDomainVectorNetwork,
    _displacement_scale,
    _material_parameters,
    _write_discontinuous_vtu,
    problem_from_spec,
)
from .vector_reference import TorchVectorFractureField


def _check_training(saved, training):
    declared = dict(training)
    declared.pop("resolved_device", None)
    if declared.pop("torch_version", None) != saved["torch_version"] or json.dumps(
        saved["training_options"], sort_keys=True, allow_nan=False
    ) != json.dumps(declared, sort_keys=True, allow_nan=False):
        raise ValueError("Model and manifest disagree on the training settings.")


def _restore_state(model, state):
    # strict=True alone permits silent dtype conversion and overwrites the
    # geometry and gauge buffers rebuilt from the scientific specification.
    template = model.state_dict()
    buffers = dict(model.named_buffers())
    if state.keys() != template.keys():
        raise ValueError("Unexpected finite-domain tensor inventory.")
    for name, value in state.items():
        expected = template[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or value.dtype != expected.dtype
            or value.shape != expected.shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid finite-domain tensor {name}.")
        if name in buffers and not torch.equal(value, expected):
            raise ValueError(f"State buffer {name} disagrees with the scientific problem.")
    model.load_state_dict(state, strict=True)


def load_finite_domain_field(manifest, *, expected_seal=None):
    """Return (problem, field) for diagnostics, including rejected results.

    Load only trusted local experiments. Integrity does not establish
    authorship. Pin the seal independently for exchanged experiments.
    """
    path = Path(manifest).resolve()
    raw = path.read_bytes()
    record = json.loads(raw)
    seal = provenance.verify_manifest(path)
    if not seal.verified or seal.seal_id != record["provenance_seal"]["seal_id"]:
        raise ValueError("Finite-domain result integrity check failed.")
    if expected_seal is not None and expected_seal != seal.seal_id:
        raise ValueError("Unexpected finite-domain seal.")
    entries = [a for a in record["provenance_seal"]["artifacts"] if a["name"] == "model_state"]
    state = path.parent / "model_state.pt"
    if len(entries) != 1 or entries[0]["path"] != state.name or state.is_symlink():
        raise ValueError("Expected one local model_state.pt.")
    data = state.read_bytes()
    if hashlib.sha256(data).hexdigest() != entries[0]["sha256"] or raw != path.read_bytes():
        raise ValueError("Changed finite-domain state or manifest.")
    saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    spec = record["metadata"]["specification"]
    if json.loads(json.dumps(saved["specification"])) != spec:
        raise ValueError("Model and manifest disagree on the scientific specification.")
    problem = problem_from_spec(SimpleNamespace(metadata=spec["metadata"]))
    _check_training(saved, record["metadata"]["training"])
    options = saved["training_options"]
    dtype = {"float32": torch.float32, "float64": torch.float64}[options["dtype"]]
    with torch.random.fork_rng(devices=[]):
        model = FiniteDomainVectorNetwork(
            problem,
            displacement_scale=_displacement_scale(problem),
            hidden_layers=tuple(options["hidden_layers"]),
            dtype=dtype,
        )
    _restore_state(model, saved["state_dict"])
    model.eval()
    return problem, TorchVectorFractureField(
        model, _material_parameters(problem), dtype=dtype, device=torch.device("cpu")
    )


def export_finite_domain_view(manifest, destination, *, expected_seal):
    """Reconstruct a split-surface VTU without changing a trusted local source.

    The new visualization is derived, not a replacement for the source seal.
    This does not promote a rejected solution or change its scientific data.
    """
    from tempfile import TemporaryDirectory

    path, output = Path(manifest).resolve(), Path(destination)
    if not isinstance(expected_seal, str) or not expected_seal:
        raise ValueError("Supply an independent source seal.")
    if output.suffix.lower() != ".vtu":
        raise ValueError("Expected a new .vtu file.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    problem, field = load_finite_domain_field(path, expected_seal=expected_seal)
    record = json.loads(path.read_bytes())
    seal = record["provenance_seal"]
    entries = [a for a in seal["artifacts"] if a["name"] == "neural_field"]
    samples = path.parent / "finite_domain_field.npz"
    if (
        seal["seal_id"] != expected_seal
        or len(entries) != 1
        or entries[0]["path"] != samples.name
        or samples.is_symlink()
    ):
        raise ValueError("Expected local, pinned field samples.")
    data = samples.read_bytes()
    if hashlib.sha256(data).hexdigest() != entries[0]["sha256"]:
        raise ValueError("Changed archived field samples.")
    with np.load(io.BytesIO(data), allow_pickle=False) as source:
        arrays = {
            name: source[name]
            for name in (
                "coordinates",
                "displacement",
                "stress",
                "crack_trace_coordinates",
                "crack_trace_visual_coordinates",
                "crack_trace_side",
                "crack_trace_id",
                "crack_trace_displacement",
                "crack_trace_stress",
            )
        }
    ids = tuple(dict.fromkeys(arrays["crack_trace_id"]))
    if ids != tuple(c.crack_id for c in problem.cracks.cracks):
        raise ValueError("Trace identity differs from crack geometry.")
    view = SimpleNamespace(
        model=field.model, device="cpu", dtype=record["metadata"]["training"]["dtype"], **arrays
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        candidate = Path(scratch) / "surface.vtu"
        _write_discontinuous_vtu(candidate, view)
        output.hardlink_to(candidate)
    return output
