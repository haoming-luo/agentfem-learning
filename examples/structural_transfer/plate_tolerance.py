"""New calibration and confirmation, conditional on three prespecified radius bands."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from plate_bands import (
    BANDS,
    COUNTS,
    digest,
    geometry_ids,
    plan,
    plate_regions,
    reference,
    save,
)


def prepare(root):
    protocol, model = plan(root)
    used = set(protocol["development"])
    for groups in protocol["draws"].values():
        for old in groups.values():
            used.update(geometry_ids(old))
    protocol["development"] = sorted(used)
    protocol["confidence"] = 1 - 0.05 / len(BANDS)
    protocol["tolerance_source"] = digest(Path(__file__))
    protocol["acceptance"] = (
        "Each band must meet original limits, bound <= 1, tail <= .05/3, "
        "and cover >=54/60 fresh observations. Marginal rank is a comparator only."
    )
    generators = iter(np.random.SeedSequence(6121805).spawn(6))
    for phase, count in COUNTS.items():
        for band, (lo, hi) in BANDS.items():
            rng = np.random.Generator(np.random.PCG64(next(generators)))
            points = rng.uniform([lo, 1.0], [hi, 1.6], (count, 2)).tolist()
            ids = geometry_ids(points)
            if len(set(ids)) != count or used.intersection(ids):
                raise ValueError("Previously used geometry")
            used.update(ids)
            protocol["draws"][phase][band] = points
    return protocol, model


def freeze(path, data):
    if not path.exists():
        save(path, data)
    if json.loads(path.read_bytes()) != data:
        raise ValueError(f"Frozen evidence changed: {path}")


def run(root, output):
    protocol, model = prepare(root)
    output.mkdir(exist_ok=True)
    path = output / "plan.json"
    if (output / "report.json").exists() or (not path.exists() and any(output.iterdir())):
        raise FileExistsError(output)
    freeze(path, protocol)
    options = {
        "model_id": protocol["model"],
        "development_ids": protocol["development"],
        "limits": protocol["limits"],
        "regions": plate_regions,
        "region_limits": protocol["region_limits"],
        "coverage": protocol["coverage"],
        "confidence": protocol["confidence"],
    }
    splits = {}
    bounds = {}
    for band, points in protocol["draws"]["calibration"].items():
        splits[band] = reference(output / ("fit_" + band), points, protocol)
        bounds[band] = learning.calibrate_field_errors(
            model, calibration=splits[band], **options
        )
        if bounds[band]["rank"] != 58:
            raise ValueError("Unexpected binomial tolerance rank")
    thresholds = output / "thresholds.json"
    freeze(thresholds, {"plan_sha256": digest(path), "by_band": bounds})
    risk = sum(b["failure_probability_upper"] for b in bounds.values())
    result = {
        "thresholds_sha256": digest(thresholds),
        "combined_risk_upper": risk,
        "bands": {},
        "passed": risk <= 0.05,
    }
    for band, points in protocol["draws"]["test"].items():

        def load(ids, group=band, samples=points):
            return reference(output / ("test_" + group), samples, protocol)

        report = learning.calibrate_field_errors(
            model,
            calibration=splits[band],
            held_out=geometry_ids(points),
            load_held_out=load,
            **options,
        )
        if {**report, "held_out": None} != bounds[band]:
            raise ValueError("Changed calibration")
        test = report["held_out"]
        marginal = sorted(report["calibration_scores"].values())[53]
        passed = (
            report["within_limits"]
            and not test["outside_limits"]
            and test["observed_coverage"] >= protocol["coverage"]
            and report["failure_probability_upper"] <= 0.05 / 3
        )
        result["bands"][band] = {
            "passed": passed,
            "bound": report["bound"],
            "marginal_bound": marginal,
            "marginal_covered": sum(s <= marginal for s in test["scores"].values()),
            **test,
        }
        result["passed"] &= passed
        print(band, passed, test["observed_coverage"], flush=True)
    save(output / "report.json", result)
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.root, args.output) else 1)
