"""Review resolution sensitivity on all 24 central challenge cases.

This is a secondary study on known cases. Freeze the triage before the
third solve; never infer ground truth or a convergence rate from two meshes.
"""

import argparse
from pathlib import Path

import numpy as np
from case import solve
from plate_bands import digest, geometry_ids, save
from plate_critical_audit import read
from plate_screen import probe_positions


def classify(a, b, threshold):
    if not (0 < min(a, b) and np.isfinite([a, b, threshold]).all()):
        raise ValueError("Expected two finite positive peak stresses.")
    gap = abs(b - a)
    margin = abs(b - threshold)
    if (a >= threshold) != (b >= threshold):
        return "changed_side"
    if margin <= gap:
        return "unresolved"
    return "above" if b >= threshold else "below"


def plan(root):
    audit = read(root / "audit.json")
    original = read(root / "plan.json")
    if (
        digest(root / "report.json") != audit["report_sha256"]
        or digest(root / "plan.json") != read(root / "report.json")["plan_sha256"]
        or digest(Path(__file__).with_name("case.py"))
        != read(root / "refinement/source.json")["solver"]
    ):
        raise ValueError("Changed source")
    threshold = original["screen_Pa"]
    cases = {}
    for name in ("near-", "near+"):
        for point in original["groups"][name]:
            key = geometry_ids([point])[0] + ".json"
            pair = [key, "refinement/" + key]
            if any(digest(root / k) != audit["cases"][k] for k in pair):
                raise ValueError("Changed stress record")
            a, b = [read(root / k)["reference_Pa"] for k in pair]
            cases[key] = {
                "point": point,
                "coarse": a,
                "medium": b,
                "decision": classify(a, b, threshold),
            }
    if len(cases) != 24:
        raise ValueError("Review every central case.")
    return {
        "source": digest(Path(__file__)),
        "audit": digest(root / "audit.json"),
        "threshold": threshold,
        "h": 0.005,
        "cases": cases,
        "scope": "Retrospective resolution challenge, not a certified interval.",
        "rule": "Abstain on a flip or when the medium mesh margin is no larger than the two-mesh difference.",
        "success": "At least one decisive case and no opposite-side result among decisive cases on the finest mesh.",
    }


def run(root, output):
    policy = plan(root)
    if not output.exists():
        output.mkdir()
        save(output / "plan.json", policy)
    if read(output / "plan.json") != policy or (output / "report.json").exists():
        raise ValueError("Completed or incompatible review")
    rows = {}
    for key, sample in policy["cases"].items():
        radius, spacing = sample["point"]
        path = output / key
        if not path.exists():
            points, _, vm = solve("plate", radius, 1e6, h=policy["h"], spacing=spacing)
            np.testing.assert_allclose(
                points, probe_positions(radius, spacing)[0], rtol=0, atol=1e-14
            )
            save(
                path,
                {
                    "point": sample["point"],
                    "plan": digest(output / "plan.json"),
                    "vm": vm.tolist(),
                },
            )
        data = read(path)
        vm = np.array(data["vm"])
        if (
            data["point"] != sample["point"]
            or data["plan"] != digest(output / "plan.json")
            or vm.shape != (192,)
            or not np.isfinite(vm).all()
            or np.min(vm) <= 0
        ):
            raise ValueError("Invalid fine field")
        fine = float(vm.max())
        medium = sample["medium"]
        above = fine >= policy["threshold"]
        wrong = (medium >= policy["threshold"]) != above
        decisive = sample["decision"] in ("above", "below")
        rows[key] = {
            "sha256": digest(path),
            "peak": fine,
            "decisive": decisive,
            "wrong_if_forced": wrong,
            "relative_change": abs(medium / fine - 1),
        }
        print(len(rows), sample["decision"], fine, flush=True)
    n = sum(r["decisive"] for r in rows.values())
    mistakes = sum(r["wrong_if_forced"] and r["decisive"] for r in rows.values())
    report = {
        "plan_sha256": digest(output / "plan.json"),
        "decisive": n,
        "abstain": len(rows) - n,
        "wrong_if_forced": sum(r["wrong_if_forced"] for r in rows.values()),
        "wrong_decisive": mistakes,
        "consistent": n > 0 and mistakes == 0,
        "rows": rows,
    }
    save(output / "report.json", report)
    return report["consistent"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.root, args.output) else 1)
