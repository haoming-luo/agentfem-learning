"""Compare load-linear structural surrogates on unseen geometry groups."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from scipy.interpolate import PchipInterpolator


def compare(data, fine):
    for key in ("size_m", "load_Pa", "points_m"):
        np.testing.assert_array_equal(data[key], fine[key])
    if data["h_m"] <= fine["h_m"]:
        raise ValueError("Expected an independently refined FEM reference.")
    size = data["size_m"]
    load = data["load_Pa"] / 1e6
    groups, indices = np.unique(size, return_inverse=True)
    if len(groups) != 21:
        raise ValueError("Expected 21 distinct geometries.")
    # Every fourth interior geometry is reserved, with both load cases.
    fit = indices % 2 == 0
    validation = indices % 4 == 1
    test = indices % 4 == 3

    def fields(d, mask):
        return {
            "displacement_m": d["u_m"][mask],
            "stress_MPa": d["vm_recovered_Pa"][mask] / 1e6,
        }

    def split(mask):
        return ([str(x) for x in size[mask]], (size[mask], load[mask]), fields(fine, mask))

    def build(method):
        fitted = {}
        for name, arr in fields(data, fit).items():
            values = arr.reshape(len(arr), -1) / load[fit, None]
            # Average the two normalized loads for each geometry, never mix groups.
            unique, inv = np.unique(size[fit], return_inverse=True)
            responses = np.stack([values[inv == i].mean(axis=0) for i in range(len(unique))])
            _, _, modes = np.linalg.svd(responses, full_matrices=False)
            basis = modes[:6]
            coeff = responses @ basis.T
            if method == "pchip":
                curve = PchipInterpolator(unique, coeff, extrapolate=False)
            else:
                from scipy.interpolate import interp1d

                curve = interp1d(unique, coeff, axis=0, bounds_error=True)
            fitted[name] = (curve, basis, arr.shape[1:])

        def predict(request):
            sizes, loads = request
            return {
                key: ((curve(sizes) @ basis) * loads[:, None]).reshape((len(sizes), *shape))
                for key, (curve, basis, shape) in fitted.items()
            }

        return predict

    mesh_gap = {}
    for k, y in fields(fine, fit).items():
        err = (fields(data, fit)[k] - y).reshape(len(y), -1)
        mesh_gap[k] = float(
            np.max(np.linalg.norm(err, axis=1) / np.linalg.norm(y.reshape(len(y), -1), axis=1))
        )
    report = learning.select_field_model(
        {method: build(method) for method in ("linear", "pchip")},
        training_ids=[str(x) for x in size[fit]],
        validation=split(validation),
        held_out=split(test),
        limits={"displacement_m": {"worst_l2": 0.05}, "stress_MPa": {"worst_l2": 0.1}},
        objective=("stress_MPa", "worst_l2"),
    )
    report["training_mesh_gap"] = mesh_gap
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--family", choices=("plate", "bracket", "pipe"))
    p.add_argument("--train-dir", default="structures")
    p.add_argument("--reference-dir", default="fine")
    args = p.parse_args()
    report = {}
    for name in [args.family] if args.family else ("plate", "bracket", "pipe"):
        with (
            np.load(args.root / args.train_dir / f"{name}.npz") as data,
            np.load(args.root / args.reference_dir / f"{name}.npz") as fine,
        ):
            report[name] = compare(data, fine)
            print(
                name,
                report[name]["selected"],
                report[name]["accepted"],
                report[name]["held_out"],
                flush=True,
            )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
