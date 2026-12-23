"""Confirm a frozen two-hole surrogate on disjoint radius bands. No training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem import campaigns, datasets, learning
from case import solve
from plate_campaign import design
from plate_challenge import freeze
from plate_compare import geometry_ids, plate_regions

BANDS = {"small": (0.15, 0.20), "middle": (0.20, 0.30), "large": (0.30, 0.35)}
COUNTS = {"calibration": 59, "test": 60}
COVERAGE = 0.90


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def plan(root):
    policy, models, _, _ = freeze(root)
    source = root / "challenge-policy.json"
    if policy != json.loads(source.read_bytes()) or policy["winner"] != "symmetric":
        raise ValueError("Original policy differs")
    check = json.loads((root / "challenge-report.json").read_bytes())
    if not check["improved"] or check["policy_sha256"] != digest(source):
        raise ValueError("Missing original confirmation")
    prior = (
        "training",
        "validation",
        "test",
        "confirmation",
        "regional",
        "calibration",
        "prospective",
        "challenge",
    )
    development = sorted({key for part in prior for key in geometry_ids(design(part))})
    used = set(development)
    draws = {}
    streams = iter(np.random.SeedSequence(12180111).spawn(6))
    for phase, count in COUNTS.items():
        draws[phase] = {}
        for band, (lo, hi) in BANDS.items():
            rng = np.random.Generator(np.random.PCG64(next(streams)))
            points = rng.uniform([lo, 1.0], [hi, 1.6], (count, 2)).tolist()
            keys = geometry_ids(points)
            if used.intersection(keys) or len(set(keys)) != count:
                raise ValueError("Repeated geometry")
            used.update(keys)
            draws[phase][band] = points
    return {
        "model": policy["winner"] + ":" + digest(source),
        "script": digest(Path(__file__)),
        "development": development,
        "draws": draws,
        "bands": {k: list(v) for k, v in BANDS.items()},
        "h": 0.0175,
        "load_Pa": 1e6,
        "coverage": COVERAGE,
        "limits": policy["limits"],
        "region_limits": policy["region_limits"],
        "acceptance": "All strata: bound <= 1, all test scores <= 1 and at least 54/60 within own bound. Pooled threshold descriptive only.",
    }, models[policy["winner"]]


def reference(root, samples, protocol):
    def evaluate(p):
        points, u, vm = solve(
            "plate", p["radius"], protocol["load_Pa"], h=protocol["h"], spacing=p["spacing"]
        )
        return campaigns.CaseOutcome(
            outputs={"peak": float(vm.max())},
            provenance={"points": points.tolist(), "u": u.T.tolist(), "vm": vm[None].tolist()},
        )

    space = campaigns.ParameterSpace.create(
        campaigns.RealParameter("radius", 0.15, 0.35, unit="m"),
        campaigns.RealParameter("spacing", 1.0, 1.6, unit="m"),
    )
    run = campaigns.create(
        name="radius_bands",
        parameter_space=space,
        evaluate=evaluate,
        outputs=(datasets.Quantity("peak", unit="Pa"),),
        scientific_inputs={"solver": Path(__file__).with_name("case.py"), "protocol": protocol},
    )
    sampling = campaigns.explicit(space, tuple({"radius": r, "spacing": d} for r, d in samples))
    result = run.run(sampling, output_directory=root)
    if result.failed or not result.scientific_inputs["complete"]:
        raise RuntimeError("Incomplete FEM reference")
    params = np.array(
        [[x.case.parameters[k] for k in ("radius", "spacing")] for x in result.records]
    )
    np.testing.assert_array_equal(params, samples)
    fields = {
        k: np.stack([x.outcome.provenance[k] for x in result.records])
        for k in ("u", "vm", "points")
    }
    print(
        root,
        "complete",
        len(params),
        "reused",
        sum(x.reused for x in result.records),
        flush=True,
    )
    return geometry_ids(params), (params, fields.pop("points")), fields


def run(root, output):
    protocol, model = plan(root)
    output.mkdir(exist_ok=True)
    path = output / "plan.json"
    if not path.exists():
        if any(output.iterdir()):
            raise FileExistsError(output)
        save(path, protocol)
    if json.loads(path.read_bytes()) != protocol:
        raise ValueError("Frozen inputs changed")
    if (output / "report.json").exists():
        raise FileExistsError(output)
    args = {
        "model_id": protocol["model"],
        "development_ids": protocol["development"],
        "limits": protocol["limits"],
        "regions": plate_regions,
        "region_limits": protocol["region_limits"],
        "coverage": protocol["coverage"],
    }
    calibration, calibrated = {}, {}
    for band, points in protocol["draws"]["calibration"].items():
        split = reference(output / ("fit_" + band), points, protocol)
        calibration[band] = split
        calibrated[band] = learning.calibrate_field_errors(model, calibration=split, **args)
    pooled = sorted(x for d in calibrated.values() for x in d["calibration_scores"].values())
    bound = pooled[int(np.ceil((len(pooled) + 1) * COVERAGE)) - 1]
    snapshot = {"plan_sha256": digest(path), "by_band": calibrated, "pooled": bound}
    receipt = output / "thresholds.json"
    if not receipt.exists():
        save(receipt, snapshot)
    if json.loads(receipt.read_bytes()) != snapshot:
        raise ValueError("Calibration changed before testing")
    result = {"thresholds_sha256": digest(receipt), "bands": {}, "passed": True}
    for band, points in protocol["draws"]["test"].items():

        def load(ids, samples=points, group=band):
            return reference(output / ("test_" + group), samples, protocol)

        report = learning.calibrate_field_errors(
            model,
            calibration=calibration[band],
            held_out=geometry_ids(points),
            load_held_out=load,
            **args,
        )
        if {**report, "held_out": None} != calibrated[band]:
            raise ValueError("Test changed calibration")
        test = report["held_out"]
        passed = bool(
            report["within_limits"]
            and not test["outside_limits"]
            and test["observed_coverage"] >= COVERAGE
        )
        result["bands"][band] = {
            "passed": passed,
            "bound": report["bound"],
            "pooled_covered": sum(x <= bound for x in test["scores"].values()),
            **test,
        }
        result["passed"] &= passed
        print(band, passed, report["bound"], test["observed_coverage"], flush=True)
    save(output / "report.json", result)
    return result["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    raise SystemExit(0 if run(a.root, a.output) else 1)
