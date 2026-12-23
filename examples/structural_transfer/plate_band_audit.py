"""Recompute every registered field error without rerunning any FEM solves."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from agentfem import campaigns
from plate_bands import BANDS, COUNTS, digest, geometry_ids, plan, save
from plate_compare import plate_regions
from plate_tolerance import prepare
from scipy.stats import binomtest


def score(request, truth, estimate, protocol):
    # Independent implementation, no shared sampled_field_errors calls.
    masks = plate_regions(request)
    masks["all"] = np.ones(request[1].shape[:2], dtype=bool)
    candidates = {}
    for region, bounds in {"all": protocol["limits"], **protocol["region_limits"]}.items():
        mask = masks[region][0]
        for field, limits in bounds.items():
            expected = truth[field][0][:, mask]
            error = estimate[field][0][:, mask] - expected
            for key, limit in limits.items():
                metric = {"worst_l2": 2, "worst_linf": np.inf}[key]
                observed = np.linalg.norm(error.ravel(), ord=metric)
                scale = np.linalg.norm(expected.ravel(), ord=metric)
                candidates[region, field, key] = float(observed / scale / limit)
    driver = max(candidates, key=candidates.get)
    return candidates[driver], driver


def audit(root, output, *, tolerance=False):
    protocol, model = prepare(root) if tolerance else plan(root)
    thresholds = json.loads((output / "thresholds.json").read_bytes())
    report = json.loads((output / "report.json").read_bytes())
    if (
        protocol != json.loads((output / "plan.json").read_bytes())
        or thresholds["plan_sha256"] != digest(output / "plan.json")
        or report["thresholds_sha256"] != digest(output / "thresholds.json")
    ):
        raise ValueError("Protocol changed")
    summary = {}
    total_time = 0.0
    calibration = []
    # Independent binomial tail at rank 58: 58 or 59 successes in 59 trials.
    tail = 59 * 0.9**58 * 0.1 + 0.9**59
    for band in BANDS:
        receipt = thresholds["by_band"][band]
        result = report["bands"][band]
        if receipt["rank"] != (58 if tolerance else 54) or receipt["held_out"] is not None:
            raise ValueError("Unexpected order statistic or prior test")
        if tolerance:
            np.testing.assert_allclose(receipt["failure_probability_upper"], tail, rtol=1e-12)
            np.testing.assert_allclose(receipt["confidence"], 1 - 0.05 / 3)
        for phase, name in (("calibration", "fit"), ("test", "test")):
            records = campaigns.read_records(output / f"{name}_{band}")
            if len(records) != COUNTS[phase]:
                raise ValueError("Unexpected case count")
            expected = protocol["draws"][phase][band]
            scores = {}
            drivers = Counter()
            for row in records:
                params = row.case.parameters
                size = [params["radius"], params["spacing"]]
                if row.case.index >= len(expected) or expected[row.case.index] != size:
                    raise ValueError("Geometry order changed")
                raw = row.outcome.provenance
                req = np.array([size]), np.array([raw["points"]])
                truth = {key: np.array([raw[key]]) for key in ("u", "vm")}
                key = geometry_ids([size])[0]
                scores[key], driver = score(req, truth, model(req), protocol)
                drivers["/".join(driver)] += 1
                total_time += row.duration_seconds
            saved = receipt["calibration_scores"] if name == "fit" else result["scores"]
            if scores.keys() != saved.keys():
                raise ValueError("Wrong score IDs")
            np.testing.assert_allclose(
                [scores[k] for k in saved], list(saved.values()), rtol=1e-12, atol=1e-13
            )
            if name == "fit":
                calibration.extend(scores.values())
                marginal = sorted(scores.values())[53]
                cutoff = sorted(scores.values())[57] if tolerance else marginal
                np.testing.assert_allclose(cutoff, receipt["bound"], rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(cutoff, result["bound"], rtol=1e-12, atol=1e-13)
        covered = sum(v <= cutoff for v in scores.values())
        n = len(scores)
        np.testing.assert_allclose(covered / n, result["observed_coverage"])
        interval = binomtest(covered, n).proportion_ci(confidence_level=0.95)
        summary[band] = {
            "test_count": n,
            "covered": covered,
            "conditional_95pct_interval": list(interval),
            "within_limits": sum(v <= 1 for v in scores.values()),
            "worst_ratio": max(scores.values()),
            "drivers": dict(drivers),
            "bound": cutoff,
        }
        if result["passed"] != (cutoff <= 1 and covered >= 54 and max(scores.values()) <= 1):
            raise ValueError("Band decision mismatch")
        if tolerance:
            np.testing.assert_allclose(marginal, result["marginal_bound"], rtol=1e-12)
        reference = marginal if tolerance else thresholds["pooled"]
        count_key = "marginal_covered" if tolerance else "pooled_covered"
        summary[band][count_key] = sum(v <= reference for v in scores.values())
        if summary[band][count_key] != result[count_key]:
            raise ValueError("Inconsistent comparison counts")
    if tolerance:
        np.testing.assert_allclose(report["combined_risk_upper"], 3 * tail, rtol=1e-12)
    else:
        np.testing.assert_allclose(
            sorted(calibration)[160], thresholds["pooled"], rtol=1e-12, atol=1e-13
        )
    if report["passed"] != all(item["passed"] for item in report["bands"].values()):
        raise ValueError("Overall decision mismatch")
    return {
        "scope": "replay only; exact binomial intervals per fixed band and frozen cutoff, not simultaneous",
        "report_sha256": digest(output / "report.json"),
        "case_seconds": total_time,
        "bands": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tolerance", action="store_true")
    args = parser.parse_args()
    data = audit(args.root, args.output, tolerance=args.tolerance)
    save(args.output / "independent.json", data)
    print(json.dumps(data, indent=2))
