"""Check fresh heat plates and a true out-of-envelope FEM fallback."""

import argparse
import json
from pathlib import Path

import numpy as np
from case import _solve

from agentfem_learning.neural_operators import load_operator


def replay(manifest, width, amplitude):
    # The problem, source family, units and grid are fixed by this example.
    axis = np.linspace(0.025, 0.975, 6)
    points = np.stack(np.meshgrid(axis * width, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    source = amplitude * np.sin(np.pi * points[:, 0] / width) * np.sin(np.pi * points[:, 1])

    def solve(request):
        _, response, _, coords, result = _solve(
            width, amplitude, input_shape=(6, 6), output_shape=(6, 6)
        )
        if result.status != "completed":
            raise RuntimeError("FEM reference did not complete.")
        order = np.linalg.norm(points[:, None] - coords[None, :], axis=-1).argmin(axis=1)
        np.testing.assert_allclose(coords[order], points)
        return {"temperature_rise": response[order][None, None, :]}

    diagnostics = {}

    def check(request, outputs):
        # Only this manufactured problem has an exact field for screening.
        exact = source / (10.0 * np.pi**2 * (width**-2 + 1.0))
        delta = outputs["temperature_rise"].ravel() - exact
        diagnostics["raw_relative_l2_vs_exact"] = float(
            np.linalg.norm(delta) / np.linalg.norm(exact)
        )
        return diagnostics["raw_relative_l2_vs_exact"] <= 0.25

    operator = load_operator(
        manifest,
        domain=lambda _: 0.75 <= width <= 1.25 and 5e4 <= amplitude <= 1.5e5,
        fallback=solve,
    )
    result = operator.predict(
        {"heat_source": source[None, None, :]},
        parameters={"plate_width": np.array([width])},
        input_geometry=points[None],
        output_queries=points[None],
        output_shapes={"temperature_rise": (1, 1, 36)},
        check=check,
    )
    report = {"width_m": width, "source": result.source, **result.diagnostics, **diagnostics}
    if result.source == "neural_operator":
        reference = solve(None)["temperature_rise"]
        error = result.outputs["temperature_rise"] - reference
        report["relative_l2"] = float(np.linalg.norm(error) / np.linalg.norm(reference))
        report["max_absolute_error_K"] = float(np.max(np.abs(error)))
        report["passed"] = report["relative_l2"] <= 0.25
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    rows = [replay(args.manifest, w, 112500.0) for w in (0.82, 1.03, 1.18, 1.32)]
    print(json.dumps(rows, indent=2, allow_nan=False))
    if (
        not any(row["source"] == "neural_operator" for row in rows)
        or any(row.get("passed") is False for row in rows)
        or rows[-1]["source"] != "high_fidelity_fallback"
    ):
        raise SystemExit(1)
