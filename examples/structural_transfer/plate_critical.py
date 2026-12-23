"""Stress-test a locked screening policy at its decision boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
from plate_bands import digest, geometry_ids, save
from plate_screen import freeze, probe_positions, route

# Distances from the threshold in units of the fixed middle-band half-width.
WINDOWS = {"near": (0, 0.08), "inside": (0.9, 1), "outside": (1, 1.1), "far": (2, 3)}
N = 12


def prepare(root, calibration, earlier):
    protocol, model, base = freeze(root, calibration)
    if json.loads((earlier / "plan.json").read_bytes()) != base:
        raise ValueError("Changed predecessor plan")
    used = set(protocol["development"])
    for split in protocol["draws"].values():
        for points in split.values():
            used.update(geometry_ids(points))
    for prior in base["bands"].values():
        used.update(geometry_ids(prior["draws"]))
    policy = base["bands"]["middle"]
    limit = base["screen_Pa"]
    rng = np.random.Generator(np.random.PCG64(6121807))
    groups = {name + side: [] for name in WINDOWS for side in ("-", "+")}
    for _ in range(100):
        params = rng.uniform([0.20, 1], [0.30, 1.6], (256, 2))
        probes = np.vstack([probe_positions(*p) for p in params])
        peaks = model((params, probes))["vm"].max(axis=(1, 2))
        distances = (peaks / limit - 1) / policy["relative_peak_bound"]
        for pair, key, d in zip(params, geometry_ids(params), distances, strict=True):
            if key in used:
                continue
            for name, (low, high) in WINDOWS.items():
                group = groups[name + ("-" if d < 0 else "+")]
                if low <= abs(d) < high and len(group) < N:
                    group.append(pair.tolist())
                    used.add(key)
        if all(len(group) == N for group in groups.values()):
            break
    else:
        raise ValueError("Insufficient independent geometries in one or more windows")
    return (
        protocol,
        model,
        {
            "source": digest(Path(__file__)),
            "predecessor": digest(earlier / "plan.json"),
            "model": base["model"],
            "screen_Pa": limit,
            "e": policy["relative_peak_bound"],
            "groups": groups,
            "windows": {key: list(value) for key, value in WINDOWS.items()},
            "criteria": base["criteria"],
            "scope": "Prediction-selected challenge, not population coverage.",
            "refine": [
                p
                for k, group in groups.items()
                for p in (group if k.startswith("near") else group[:2])
            ],
            "refinement_h": protocol["h"] / 2,
        },
    )


def summary(rows, limit):
    direct = [r for r in rows if r["direct"]]
    return {
        "count": len(rows),
        "direct": len(direct),
        "fallback": len(rows) - len(direct),
        "wrong_unchecked": sum(
            (r["predicted_Pa"] >= limit) != (r["reference_Pa"] >= limit) for r in rows
        ),
        "false_below_unchecked": sum(
            r["predicted_Pa"] < limit <= r["reference_Pa"] for r in rows
        ),
        "wrong_routed": sum(not r["correct"] for r in rows),
        "worst_direct_ratio": max((r["direct_error_ratio"] for r in direct), default=None),
    }


def run(root, calibration, earlier, output):
    protocol, model, plan = prepare(root, calibration, earlier)
    output.mkdir()
    save(output / "plan.json", plan)
    limit = plan["screen_Pa"]
    split = {}
    all_rows = []
    for key, points in plan["groups"].items():
        rows = []
        for point in points:
            row = route(point, {"relative_peak_bound": plan["e"]}, limit, model, protocol)
            save(output / (geometry_ids([point])[0] + ".json"), row)
            rows.append(row)
        all_rows.extend(rows)
        split[key] = summary(rows, limit)
        print(key, split[key], flush=True)
    total = summary(all_rows, limit)
    passed = (
        total["direct"] >= len(all_rows) / 2
        and total["wrong_routed"] == 0
        and total["worst_direct_ratio"] <= 1
    )
    report = {
        "plan_sha256": digest(output / "plan.json"),
        "groups": split,
        "total": total,
        "accepted_against_reference_mesh": passed,
    }
    save(output / "report.json", report)
    print(total, flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "calibration", "earlier", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(**vars(args)) else 1)
