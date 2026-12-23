"""Validate threshold decisions on the FEM audit mesh and its h/2 subset."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from plate_band_audit import score
from plate_bands import digest, geometry_ids, save
from plate_critical import WINDOWS, N, prepare
from plate_screen import calibration as reconstruct
from plate_screen import plate_regions, probe_positions


def read(path):
    return json.loads(path.read_bytes())


def audit(root, calibration, earlier, output):
    protocol, model, plan = prepare(root, calibration, earlier)
    mesh = output / "refinement"
    report = read(output / "report.json")
    source = read(mesh / "source.json")
    if (
        plan != read(output / "plan.json")
        or source["plan_sha256"] != digest(output / "plan.json")
        or report["plan_sha256"] != source["plan_sha256"]
        or source["solver"] != digest(Path(__file__).with_name("case.py"))
        or source["source"] != digest(Path(__file__).with_name("plate_critical_mesh.py"))
    ):
        raise ValueError("Source or plan mismatch")
    limit = plan["screen_Pa"]
    e = plan["e"]
    receipt = reconstruct(calibration, protocol, model, "middle")
    pinned = read(earlier / "plan.json")["bands"]["middle"]["calibration_id"]
    signatures = {}
    observations = []
    fine = []
    for group, points in plan["groups"].items():
        low, high = WINDOWS[group[:-1]]
        for point in points:
            request = np.array([point]), probe_positions(*point)
            fields = model(request)
            interval = learning.calibrated_peak_interval(
                fields["vm"],
                field="vm",
                calibration=receipt,
                model_id=plan["model"],
                expected_calibration=pinned,
                regions=plate_regions(request),
            )
            peak = float(fields["vm"].max())
            distance = (peak / limit - 1) / e
            if not low <= abs(distance) < high or (distance < 0) != group.endswith("-"):
                raise ValueError("Incorrect challenge group")
            key = geometry_ids([point])[0] + ".json"
            row = read(output / key)
            np.testing.assert_allclose(row["interval_Pa"], interval[0], rtol=1e-12)
            signatures[key] = digest(output / key)
            np.testing.assert_allclose(peak, row["predicted_Pa"], rtol=1e-12)
            np.testing.assert_allclose(
                row["interval_Pa"], [peak / (1 + e), peak / (1 - e)], rtol=1e-12
            )
            direct = distance < -1 or distance >= 1
            prediction = peak >= limit
            target = row["reference_Pa"]
            flag = prediction if direct else target >= limit
            if (
                row["geometry"] != point
                or not np.isfinite(target)
                or target <= 0
                or direct != row["direct"]
                or row["source"]
                != (
                    "symmetric_multifidelity_interpolation"
                    if direct
                    else "high_fidelity_fallback"
                )
                or flag != row["flag"]
                or (flag == (target >= limit)) != row["correct"]
                or direct != (row["direct_error_ratio"] is not None)
            ):
                raise ValueError(f"Inconsistent evidence: {key}")
            observations.append((group, row))
            if point not in plan["refine"]:
                continue
            case = read(mesh / key)
            signatures["refinement/" + key] = digest(mesh / key)
            truth = {k: np.asarray([case[k]]) for k in ("u", "vm")}
            refined = float(truth["vm"].max())
            if (
                case["geometry"] != point
                or refined != case["reference_Pa"]
                or truth["u"].shape != (1, 2, 192)
                or truth["vm"].shape != (1, 1, 192)
                or not all(np.isfinite(x).all() for x in truth.values())
            ):
                raise ValueError("Invalid refinement")
            ratio, _ = score(request, truth, fields, protocol)
            fine.append(
                {
                    "id": key,
                    "group": group,
                    "direct": direct,
                    "peak_relative_change": abs(target / refined - 1),
                    "decision_flipped": (target >= limit) != (refined >= limit),
                    "wrong_unchecked": prediction != (refined >= limit),
                    "wrong_routed": flag != (refined >= limit),
                    "surrogate_ratio": ratio,
                }
            )
    if len(signatures) != 8 * N + len(plan["refine"]) or len(fine) != len(plan["refine"]):
        raise ValueError("Missing or repeated sample")
    if report["groups"].keys() != plan["groups"].keys():
        raise ValueError("Incorrect group list")
    for name, items in [*report["groups"].items(), ("total", report["total"])]:
        rows = [row for group, row in observations if group == name or name == "total"]
        direct = [r["direct_error_ratio"] for r in rows if r["direct"]]
        expected = {
            "count": len(rows),
            "direct": len(direct),
            "fallback": len(rows) - len(direct),
            "wrong_routed": sum(r["flag"] != (r["reference_Pa"] >= limit) for r in rows),
            "wrong_unchecked": sum(
                (r["predicted_Pa"] - limit >= 0) != (r["reference_Pa"] - limit >= 0)
                for r in rows
            ),
            "false_below_unchecked": sum(
                r["predicted_Pa"] < limit <= r["reference_Pa"] for r in rows
            ),
            "worst_direct_ratio": max(direct, default=None),
        }
        if expected != items:
            raise ValueError("Inconsistent counts")
    total = report["total"]
    passed = (
        total["direct"] * 2 >= len(observations)
        and total["wrong_routed"] == 0
        and total["worst_direct_ratio"] <= 1
    )
    if passed != report["accepted_against_reference_mesh"]:
        raise ValueError("Invalid decision")
    return {
        "report_sha256": digest(output / "report.json"),
        "source_sha256": digest(mesh / "source.json"),
        "audit_sha256": digest(Path(__file__)),
        "calibration_id": pinned,
        "accepted_against_reference_mesh": passed,
        "counts": total,
        "refinement": {
            "count": len(fine),
            "flips": sum(r["decision_flipped"] for r in fine),
            "wrong_unchecked": sum(r["wrong_unchecked"] for r in fine),
            "wrong_routed": sum(r["wrong_routed"] for r in fine),
            "max_peak_relative_change": max(r["peak_relative_change"] for r in fine),
            "direct": sum(r["direct"] for r in fine),
            "max_direct_ratio": max(r["surrogate_ratio"] for r in fine if r["direct"]),
        },
        "rows": fine,
        "cases": signatures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "calibration", "earlier", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = audit(**vars(args))
    save(args.output / "audit.json", report)
    print(report["counts"], report["refinement"])
