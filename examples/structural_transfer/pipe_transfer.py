"""Cross-check unseen geometry and new query resolution against Lamé and FEM."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from case import solve
from rank import fit, read
from scipy.interpolate import RegularGridInterpolator

from agentfem_learning.neural_operators import load_operator


def annulus(size, nr, nt):
    radial = np.linspace(1 - size + 0.015, 0.985, nr)
    angle = np.linspace(0.025, np.pi / 2 - 0.025, nt)
    r, t = np.meshgrid(radial, angle, indexing="ij")
    return np.column_stack(((r * np.cos(t)).ravel(), (r * np.sin(t)).ravel()))


def lame(points, size, pressure):
    """Open-ended cylinder, unit outer radius, plane stress (Pa and m)."""
    a = 1 - size
    r = np.linalg.norm(points, axis=1)
    if not (0 < a < 1 and np.all((r >= a) & (r <= 1))):
        raise ValueError("Query outside the annular solid.")
    mean = pressure * a**2 / (1 - a**2)
    radial = mean * (1 - 1 / r**2)
    hoop = mean * (1 + 1 / r**2)
    vm = np.sqrt(radial**2 - radial * hoop + hoop**2)
    ur = r * (hoop - 0.3 * radial) / 210e9
    return vm, points * (ur / r)[:, None]


def errors(actual, reference):
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise ValueError("Expected finite predictions at every query.")
    return (
        np.linalg.norm((actual - reference).reshape(len(actual), -1), axis=1)
        / np.linalg.norm(reference.reshape(len(actual), -1), axis=1)
    ).tolist()


def evaluate(root, manifest, *, confirm=False):
    record = json.loads(manifest.read_bytes())
    meta = record["metadata"]["dataset"]["metadata"]
    if (meta["family"], meta["coordinate_unit"], meta["coordinate_system"]) != (
        "pipe",
        "m",
        "cartesian",
    ):
        raise ValueError("Expected the pipe training artifact in Cartesian metres.")
    sizes = np.array([0.163, 0.196, 0.233, 0.282, 0.337])
    loads = np.array([1.2, 1.4, 1.6, 1.8, 1.7]) * 1e6
    if confirm:
        sizes = np.array([0.172, 0.214, 0.256, 0.303, 0.342])
        loads = np.array([1.85, 1.55, 1.35, 1.25, 1.65]) * 1e6
    with np.load(root / "structures" / "pipe.npz") as data:
        if np.isclose(sizes[:, None], data["size_m"]).any():
            raise ValueError("Unexpected geometry overlap with the original sweep.")
    points = np.stack([annulus(s, 8, 24) for s in sizes])
    queries = np.stack([annulus(s, 13, 37) for s in sizes])
    exact = np.stack([lame(q, s, p)[0] for q, s, p in zip(queries, sizes, loads, strict=True)])
    operator = load_operator(
        manifest,
        expected_seal=record["provenance_seal"]["seal_id"],
        domain=lambda req: bool(
            np.all(
                (0.15 <= req["parameters"]["size_m"]) & (req["parameters"]["size_m"] <= 0.35)
            )
            and np.all(
                (1e6 <= req["fields"]["nominal_load"]) & (req["fields"]["nominal_load"] <= 2e6)
            )
        ),
    )

    def predict(q, pressures=loads):
        result = operator.predict(
            {
                "nominal_load": np.broadcast_to(
                    pressures[:, None, None], (len(sizes), 1, 192)
                ).copy()
            },
            parameters={"size_m": sizes},
            input_geometry=points,
            output_queries=q,
            output_shapes={"recovered_vm": (len(sizes), 1, q.shape[1])},
        )
        return result

    gino = predict(queries).outputs["recovered_vm"][:, 0]
    # Only valid for a fixed load direction, linear elasticity and p > 0.
    proportional = learning.scale_linear_response(
        predict(queries, np.full_like(loads, 1e6)),
        load_ratios=loads / 1e6,
        target_in_domain=np.all((loads >= 1e6) & (loads <= 2e6)),
        assumption="Plane stress; linear elasticity, zero imposed displacement, positive internal pressure.",
    )
    scaled = proportional.outputs["recovered_vm"][:, 0]
    coarse = predict(points).outputs["recovered_vm"][:, 0]
    coarse_exact = np.stack(
        [lame(q, s, p)[0] for q, s, p in zip(points, sizes, loads, strict=True)]
    )
    permutation = np.random.default_rng(2026).permutation(queries.shape[1])
    permuted = predict(queries[:, permutation]).outputs["recovered_vm"][:, 0]
    np.testing.assert_allclose(permuted, gino[:, permutation], rtol=1e-5, atol=1.0)
    train, y, _ = read(root / "structures" / "pipe.npz", "training")
    pod = fit("pod_pchip", train, y, 2026)((sizes, loads / 1e6, points)) * 1e6

    # POD cannot directly query arbitrary coordinates. Interpolate only in
    # the known material grid, using no reference labels from this study.
    def grid(n, m):
        return np.linspace(0, 1, n), np.linspace(0, 1, m)

    dense_grid = np.stack(np.meshgrid(*grid(13, 37), indexing="ij"), axis=-1)
    baseline = np.stack(
        [
            RegularGridInterpolator(grid(8, 24), row.reshape(8, 24))(dense_grid).ravel()
            for row in pod
        ]
    )
    fem_s, fem_u = [], []
    for q, s, p in zip(queries, sizes, loads, strict=True):
        _, disp, stress = solve("pipe", s, p, h=0.0175, queries=q)
        fem_s.append(stress)
        fem_u.append(disp)
    exact_u = np.stack(
        [lame(q, s, p)[1] for q, s, p in zip(queries, sizes, loads, strict=True)]
    )
    scores = {
        "fem_displacement": errors(np.stack(fem_u), exact_u),
        "fem_vm": errors(np.stack(fem_s), exact),
        "gino_vm": errors(gino, exact),
        "gino_original_queries_vm": errors(coarse, coarse_exact),
        "gino_unit_load_scaled_vm": errors(scaled, exact),
        "pod_pchip_interpolated_vm": errors(baseline, exact),
    }
    return {
        "training_seal": operator.seal_id,
        "partition": "confirmation" if confirm else "diagnostic",
        "linear_response": proportional.diagnostics["linear_response"],
        "size_m": sizes.tolist(),
        "pressure_pa": loads.tolist(),
        "input_points": 192,
        "output_points": queries.shape[1],
        "relative_l2_against_lame": scores,
        "query_permutation_passed": True,
        "fem_control_passed": max(scores["fem_vm"] + scores["fem_displacement"]) <= 0.01,
        "gino_passed": max(scores["gino_vm"]) <= 0.10,
        "scaled_passed": max(scores["gino_unit_load_scaled_vm"]) <= 0.10,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    report = evaluate(args.root, args.manifest, confirm=args.confirm)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(encoded + "\n")
    print(encoded)
    raise SystemExit(0 if report["fem_control_passed"] and report["gino_passed"] else 1)
