"""Replay frozen sampling policies against two finer bracket discretizations."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import campaigns, datasets, learning
from case import solve
from scipy.interpolate import PchipInterpolator


def _frozen(root, record, sizes):
    predictions = {}
    base = None
    for name in ("uniform", "disagreement"):
        data = datasets.ScientificFieldDataset.read(root / name / "fields")
        receipt = record["acquisition"][name]
        if data.fingerprint != receipt["training_fingerprint_after"]:
            raise ValueError("Fitted data differ from the acquisition receipt.")
        x = data.parameters["size"]
        acquired = set(receipt["acquired_case_ids"])
        initial = sorted(i for i, key in enumerate(data.case_ids) if key not in acquired)
        if len(initial) != 5 or len(x) != 9 or np.isclose(sizes[:, None], x).any():
            raise ValueError("Unequal budgets or overlap with training data.")
        common = data.subset(initial)
        np.testing.assert_allclose(
            np.sort(common.parameters["size"]), np.linspace(0.15, 0.35, 5)
        )
        if base is None:
            base = common.sample_fingerprint
        elif base != common.sample_fingerprint:
            raise ValueError("Acquisition policies do not share the same initial fields.")
        order = np.argsort(x)
        predictions[name] = {
            key: PchipInterpolator(
                x[order], data.fields[key][order], axis=0, extrapolate=False
            )(sizes)
            for key in ("vm", "u")
        }
    return predictions


def _reference(root, sizes, h):
    def evaluate(values):
        points, u, vm = solve("bracket", values["size"], 1e6, h=h)
        return campaigns.CaseOutcome(
            outputs={"peak": float(vm.max())},
            provenance={"probes": points.tolist(), "u": u.T.tolist(), "vm": vm[None].tolist()},
        )

    space = campaigns.ParameterSpace.create(
        campaigns.RealParameter("size", 0.15, 0.35, unit="m")
    )
    run = campaigns.create(
        name="bracket_fine_reference",
        parameter_space=space,
        outputs=(datasets.Quantity("peak", unit="Pa"),),
        evaluate=evaluate,
        scientific_inputs={
            "source": Path(__file__).with_name("case.py"),
            "h": h,
            "load_Pa": 1e6,
        },
    )
    plan = campaigns.explicit(space, tuple({"size": s} for s in sizes))
    result = run.run(plan, output_directory=root / f"h{h}")
    if result.failed or not result.scientific_inputs["complete"]:
        raise RuntimeError("Bracket FEM campaign incomplete.")
    np.testing.assert_array_equal([r.case.parameters["size"] for r in result.records], sizes)
    fields = {
        k: np.stack([r.outcome.provenance[k] for r in result.records])
        for k in ("probes", "u", "vm")
    }
    return result.scientific_inputs["fingerprint"], fields


def compare(source, output):
    record = json.loads((source / "comparison.json").read_bytes())
    old = np.array(record["audit_sizes"])
    new = np.linspace(0.1553, 0.3447, 12)
    if np.isclose(old[:, None], new).any():
        raise ValueError("New holdout must be separate from the original audit.")
    sizes = np.concatenate((old, new))
    predictions = _frozen(source, record, sizes)
    a, coarse = _reference(output, sizes, 0.00875)
    b, fine = _reference(output, sizes, 0.005)
    np.testing.assert_array_equal(coarse.pop("probes"), fine.pop("probes"))
    report = {
        "training": {
            n: r["training_fingerprint_after"] for n, r in record["acquisition"].items()
        },
        "reference_inputs": {"8.75mm": a, "5mm": b},
    }
    for name, ids in (("replay", slice(len(old))), ("new", slice(len(old), None))):
        measures = {}
        for model, values in {"fem_change": coarse, **predictions}.items():
            measures[model] = {}
            for field, ref in fine.items():
                scores = learning.sampled_field_errors(ref[ids], values[field][ids])["all"]
                errors = np.linalg.norm(
                    values[field][ids] - ref[ids], axis=(1, 2)
                ) / np.linalg.norm(ref[ids], axis=(1, 2))
                measures[model][field] = {
                    **scores,
                    "median": float(np.median(errors)),
                    "worst_size": float(sizes[ids][np.argmax(errors)]),
                }
        change = measures["fem_change"]
        report[name] = {
            "sizes": sizes[ids].tolist(),
            "scores": measures,
            "resolution_pass": change["vm"]["worst_l2"] <= 0.01
            and change["u"]["worst_l2"] <= 0.005
            and change["vm"]["peak_relative"] <= 0.02,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    target = args.output / "comparison.json"
    if target.exists():
        raise FileExistsError(target)
    report = compare(args.source, args.output)
    with target.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    raise SystemExit(0 if all(report[k]["resolution_pass"] for k in ("replay", "new")) else 1)
