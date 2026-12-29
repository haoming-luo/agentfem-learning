"""Frozen-run comparison on new combinations of width, load and query grid."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from agentfem import datasets, learning, provenance
from case import _solve
from scipy.interpolate import RegularGridInterpolator

from agentfem_learning.neural_operators import load_operator

WIDTHS = (0.763, 0.796, 0.833, 0.878, 0.924, 0.968, 1.012, 1.052, 1.093, 1.142, 1.194, 1.237)
LOADS = (67500, 137500)
FOLLOW_UP = (0.757, 0.784, 0.841, 0.862, 0.913, 0.982, 1.023, 1.067, 1.084, 1.127, 1.179, 1.243)
PARTITIONS = {
    "training": "training_dataset",
    "validation": "validation_dataset",
    "test": "query_test_dataset",
}


def _domain(request):
    w = request["parameters"]["plate_width"]
    return bool(np.all((w >= 0.75) & (w <= 1.25)))


def _read(root, widths):
    path = root / "training/result.json"
    if not provenance.verify_manifest(path).verified:
        raise ValueError(f"Invalid training evidence: {path}")
    result = json.loads(path.read_text())
    parts = {
        name: datasets.ScientificFieldDataset.read(root / folder / "manifest.json")
        for name, folder in PARTITIONS.items()
    }
    for data in parts.values():
        if np.isclose(data.parameters["plate_width"][:, None], widths).any():
            raise ValueError("Confirmation widths overlap previous partitions.")
    partitions = {k: d.fingerprint for k, d in parts.items()}
    if partitions != result["metadata"]["data_quality"]["partition_fingerprints"]:
        raise ValueError("Dataset manifests do not belong to the declared run.")
    report = {
        "partitions": partitions,
        "eligible": result["verification"]["acceptable"],
        "options": result["metadata"]["training_options"],
        "device": result["metadata"]["training"]["device"],
        "checks": {
            claim["name"]: {"actual": claim["actual"], "status": claim["status"]}
            for claim in result["verification"]["claims"]
        },
    }
    operator = None
    if report["eligible"]:
        operator = load_operator(path, expected_partitions=partitions, domain=_domain)
    return operator, parts, report


def _interpolant(data):
    # Fit only the normalized 100 kW/m³ response on the registered training grid.
    ids = np.flatnonzero([c["source_amplitude"] == 1e5 for c in data.case_metadata])
    width = data.parameters["plate_width"]
    ids = ids[np.argsort(width[ids])]
    grid = np.linspace(0.025, 0.975, 6)
    xy = data.coordinates["response_points"][ids].copy()
    xy[:, :, 0] /= width[ids, None]
    expected = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(36, 2)
    if not np.allclose(xy, expected):
        raise ValueError("Baseline needs the registered 6x6 ij grid.")
    return RegularGridInterpolator(
        (width[ids], grid, grid), data.fields["temperature_rise"][ids].reshape(-1, 6, 6)
    )


def _reference(widths, loads, side):
    rows = []
    for width, load in zip(widths, loads, strict=True):
        source, response, points, queries, result = _solve(
            float(width), float(load), input_shape=(6, 6), output_shape=(side, side)
        )
        if result.status != "completed":
            raise ValueError(f"Failed reference: width={width}, load={load}")
        rows.append((source, response, points, queries))
    source, fem, inputs, queries = map(np.stack, zip(*rows, strict=True))
    w = widths[:, None]
    exact = (
        loads[:, None]
        * np.sin(np.pi * queries[..., 0] / w)
        * np.sin(np.pi * queries[..., 1])
        / (10 * np.pi**2 * (w**-2 + 1))
    )
    return source, fem, inputs, queries, exact


def _predict(model, values, widths, inputs, queries):
    return model.predict(
        {"heat_source": values[:, None, :]},
        parameters={"plate_width": widths},
        input_geometry=inputs,
        output_queries=queries,
        output_shapes={"temperature_rise": (len(widths), 1, queries.shape[1])},
    )


def _score(reference, value, widths, loads):
    stats = learning.sampled_field_errors(reference, value)["all"]
    case = np.argmax(
        np.linalg.norm(reference - value, axis=1) / np.linalg.norm(reference, axis=1)
    )
    return {
        **stats,
        "worst_l2_width_m": float(widths[case]),
        "worst_l2_load_W_m3": float(loads[case]),
    }


def confirm(roots, *, follow_up=False, seeds=(2026, 2027)):
    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Declare at least two distinct seeds before comparison.")
    design = FOLLOW_UP if follow_up else WIDTHS
    widths, loads = np.array(list(product(design, LOADS))).T
    runs, models, signatures = [], {}, set()
    reference = None
    for root in roots:
        model, parts, report = _read(root, design)
        options = dict(report["options"])
        variant = (
            options.pop("seed"),
            options.pop("output_weighting_function"),
            options.pop("input_radius"),
        )
        if variant in signatures:
            raise ValueError("Duplicate seed, output kernel and input radius.")
        signatures.add(variant)
        identity = {
            "samples": {k: d.sample_fingerprint for k, d in parts.items()},
            "contracts": {k: d.metadata["scientific_contract"] for k, d in parts.items()},
            "loads": {
                k: [c["source_amplitude"] for c in d.case_metadata] for k, d in parts.items()
            },
            "common_options": options,
            "actual_device": report["device"],
        }
        if reference is None:
            reference = identity
            baseline = _interpolant(parts["training"])
        elif identity != reference:
            raise ValueError("Non-comparable partitions, contracts or fit options.")
        name = f"{variant[1] or 'hard'}_{variant[0]}"
        if variant[2] == 1.5:
            name += "_full"
        runs.append({"name": name, **report})
        if model is not None:
            models[name] = model

    expected = set(product(seeds, (None, "half_cos"), (0.45,)))
    if follow_up:
        expected |= set(product(seeds, ("half_cos",), (1.5,)))
    if signatures != expected:
        raise ValueError("Supply all required variants and seeds, including rejected runs.")
    audit = {}
    for side in (6, 9):
        source, fem, inputs, queries, exact = _reference(widths, loads, side)
        w = np.broadcast_to(widths[:, None], fem.shape)
        q = np.stack((w, np.clip(queries[..., 0] / w, 0.025, 0.975), queries[..., 1]), axis=-1)
        ratios = loads / 1e5
        fields = {"registered_linear": baseline(q) * ratios[:, None]}
        for name, model in models.items():
            direct = _predict(model, source, widths, inputs, queries)
            fields[name] = direct.outputs["temperature_rise"][:, 0]
            scaled = learning.scale_linear_response(
                _predict(model, source / ratios[:, None], widths, inputs, queries),
                load_ratios=ratios,
                assumption="Constant conductivity, fixed geometry and zero boundary temperature rise.",
                target_in_domain=bool(np.all((loads >= 5e4) & (loads <= 1.5e5))),
            )
            fields[name + "_scaled"] = scaled.outputs["temperature_rise"][:, 0]
        audit[str(side)] = {
            "fem_vs_exact": learning.sampled_field_errors(exact, fem)["all"],
            "comparison": {
                name: {
                    k: _score(ref, value, widths, loads)
                    for k, ref in (("fem", fem), ("exact", exact))
                }
                for name, value in fields.items()
            },
        }
    return {
        "runs": runs,
        "required_seeds": seeds,
        "widths_m": design,
        "loads_W_m3": LOADS,
        "sample_fingerprints": reference["samples"],
        "grids": audit,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--follow-up", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    encoded = json.dumps(
        confirm(args.roots, follow_up=args.follow_up, seeds=args.seeds), allow_nan=False, indent=2
    )
    with args.output.open("x") as stream:
        stream.write(encoded + "\n")
