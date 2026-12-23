"""Post-hoc sensitivity diagnostic at the frozen fit; no retuning or FEM calls."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import datasets
from design import features, parameters
from fidelity import KERNEL, SEEDS, fields, fit_online, holdout_rows
from fidelity_trial import run

from agentfem_learning.reduced import KernelFieldRegressor


def response(weights, values):
    return np.tensordot(weights, values, axes=1)


def influence(weights):
    sensitivity = np.abs(weights).sum(axis=1)
    return {"median": float(np.median(sensitivity)), "max": float(sensitivity.max())}


def diagnostics(root, pin):
    run(root, "replay", pin)
    read = datasets.ScientificFieldDataset.read
    test = read(root / "test" / "fields")
    paid = read(root / "requests" / "fields")
    q = features(holdout_rows())
    results = {}
    for seed in SEEDS:
        folder = root / str(seed)
        f = read(folder / "fine" / "fields")
        c = read(folder / "coarse" / "fields")

        def raw(data):
            return KernelFieldRegressor.fit(
                features(parameters(data)), fields(data), **KERNEL
            ).label_weights(q)

        wf = raw(f)
        wc = raw(c)
        # Same ridge hyperparameters at the first 16 paired anchor features.
        # Derivatives do not depend on the target value.
        wd = raw(f.subset(range(16)))
        wc[:, :16] -= wd
        wo = fit_online(c.subset(range(20)), f.subset(range(14))).label_weights(paid)
        with (
            np.load(folder / "fine.npz", allow_pickle=False) as fine,
            np.load(folder / "offline.npz", allow_pickle=False) as offline,
            np.load(folder / "online.npz", allow_pickle=False) as online,
        ):
            for key in ("u", "vm"):
                y = f.fields[key]
                b = c.fields[key]
                base = paid.fields[key]
                atol = 1e-14 if key == "u" else 1e-3
                for expected, estimate in (
                    (fine[key], response(wf, y)),
                    (offline[key], response(wc, b) + response(wd, y[:16])),
                    (online[key], base + response(wo, y[:14] - b[:14])),
                ):
                    np.testing.assert_allclose(expected, estimate, rtol=1e-8, atol=atol)
            error = paid.fields["vm"] - test.fields["vm"]
            increment = online["vm"] - paid.fields["vm"]
            method = {"circle": slice(20), "ellipse": slice(20, 40)}
            stats = {}
            for name, idx in method.items():
                before = error[idx].reshape(20, -1)
                shift = increment[idx].reshape(20, -1)
                norms = np.linalg.norm(before, axis=1)
                size = np.linalg.norm(shift, axis=1)
                cosine = np.sum(-before * shift, axis=1) / (norms * size)
                stats[name] = {
                    "fine": influence(wf[idx]),
                    "offline_coarse": influence(wc[idx]),
                    "offline_fine": influence(wd[idx]),
                    "online_delta": influence(wo[idx]),
                    "median_cosine_to_needed_shift": float(np.median(cosine)),
                    "median_shift_over_initial_error": float(np.median(size / norms)),
                    "better_stress_l2": int(
                        np.sum(np.linalg.norm(before + shift, axis=1) < norms)
                    ),
                    "negative_offline_vm_cases": int(
                        np.sum(offline["vm"][idx].min(axis=(1, 2)) < 0)
                    ),
                }
            results[str(seed)] = stats
    return {"post_hoc": True, "review": pin, "seeds": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = diagnostics(args.root, args.pin)
    text = json.dumps(report, sort_keys=True, allow_nan=False, indent=2)
    if args.out is None:
        print(text)
    else:
        with args.out.open("x") as stream:
            stream.write(text + "\n")
