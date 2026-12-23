"""Check all saved screening decisions from installed packages, no FEM rerun."""

import argparse
import json
from pathlib import Path

import numpy as np
from plate_bands import digest, geometry_ids, save
from plate_screen import freeze, probe_positions


def audit(root, calibration, output):
    _, model, plan = freeze(root, calibration)
    report = json.loads((output / "report.json").read_bytes())
    if json.loads((output / "plan.json").read_bytes()) != plan or report[
        "plan_sha256"
    ] != digest(output / "plan.json"):
        raise ValueError("Plan or calibration mismatch")
    threshold = plan["screen_Pa"]
    direct = wrong = naive = outside = 0
    worst = 0.0
    count = 0
    cases = {}
    bands = {}
    for name, policy in plan["bands"].items():
        epsilon = policy["relative_peak_bound"]
        summary = {"direct": 0, "fallback": 0, "below": 0, "above_or_equal": 0}
        for point in policy["draws"]:
            path = output / (geometry_ids([point])[0] + ".json")
            cases[path.name] = digest(path)
            row = json.loads(path.read_bytes())
            fields = model((np.asarray([point]), probe_positions(*point)))
            value = float(fields["vm"].max())
            # Re-express the inverse interval decision in prediction space.
            clear = value < threshold * (1 - epsilon) or value >= threshold * (1 + epsilon)
            reference = row["reference_Pa"]
            if not np.isfinite(reference) or reference <= 0:
                raise ValueError("Invalid archived FEM probe maximum")
            np.testing.assert_allclose(value, row["predicted_Pa"], rtol=1e-12)
            np.testing.assert_allclose(
                np.asarray(row["interval_Pa"]) * [1 + epsilon, 1 - epsilon], value, rtol=1e-12
            )
            above = reference >= threshold
            predicted = value >= threshold
            source = (
                "symmetric_multifidelity_interpolation" if clear else "high_fidelity_fallback"
            )
            if (
                row["geometry"] != point
                or row["direct"] != clear
                or row["source"] != source
                or row["flag"] != (predicted if clear else above)
                or row["correct"] != (row["flag"] == above)
            ):
                raise ValueError(f"Incorrect route or classification: {path}")
            if clear:
                ratio = row["direct_error_ratio"]
                if not np.isfinite(ratio) or ratio < 0:
                    raise ValueError("Missing direct field audit")
                worst = max(worst, ratio)
            elif row["direct_error_ratio"] is not None:
                raise ValueError("Fallback cannot count as a surrogate score")
            count += 1
            direct += int(clear)
            naive += int(above != predicted)
            wrong += int(clear and above != predicted)
            outside += int(abs(value - reference) > epsilon * reference)
            summary["direct" if clear else "fallback"] += 1
            summary["above_or_equal" if above else "below"] += 1
        bands[name] = summary
    accepted = wrong == 0 and worst <= 1 and 2 * direct >= count
    if len(cases) != count or report != {
        "plan_sha256": digest(output / "plan.json"),
        "direct": direct,
        "fallback": count - direct,
        "total_FEM_including_audit": count,
        "wrong_direct": wrong,
        "wrong_unchecked": naive,
        "worst_direct_error_ratio": worst if direct else None,
        "accepted": accepted,
    }:
        raise ValueError("Summary mismatch")
    return {
        "scope": "Recomputed model and routing; FEM maxima and field ratios from stored records.",
        "report_sha256": digest(output / "report.json"),
        "bands": bands,
        "outside_peak_interval": outside,
        "cases": cases,
        "accepted": accepted,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.calibration, args.output)
    save(args.output / "routing.json", result)
    print(result["bands"], result["outside_peak_interval"])
    raise SystemExit(0 if result["accepted"] else 1)
