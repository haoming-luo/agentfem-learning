"""Read both complete online arms without a solver or any prediction runtime.

Use the plan ID saved before the run. This independently checks probe layout,
counts, cost and decisions. It does not authenticate the external timing log.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem import learning, provenance


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def coords(r, d):
    centers = [1.5 - d / 2, 1.5 + d / 2]
    return np.array(
        [
            [center + a * np.cos(t), 0.5 + a * np.sin(t)]
            for center in centers
            for a in np.linspace(r + 0.018, 0.46, 4)
            for t in np.arange(24) * np.pi / 12
        ]
    ).T


def ratios(actual, predicted):
    # Independent of the implementation of sampled_field_errors.
    result = {}
    for name, limit in (("u", 0.05), ("vm", 0.10)):
        a = actual[name]
        err = predicted[name] - a
        result[name + "_l2"] = float(np.linalg.norm(err) / np.linalg.norm(a) / limit)
    indices = np.arange(192)
    masks = {"left": indices < 24, "right": (indices >= 96) & (indices < 120)}
    masks["outer"] = ~(masks["left"] | masks["right"])
    for name, mask in masks.items():
        a = actual["vm"][0, mask]
        err = predicted["vm"][0, mask] - a
        for kind, order, limit in (("l2", 2, 0.05), ("linf", np.inf, 0.08)):
            result[name + "_" + kind] = float(
                np.linalg.norm(err, order) / np.linalg.norm(a, order) / limit
            )
    require(all(np.isfinite(x) for x in result.values()), "Invalid error ratios")
    return result


def side(row):
    first, *checks = row["calls"]
    peak = first["peak_Pa"]
    require(first["h_m"] == 0.0175 and 0 < peak < np.inf, "Invalid reference")
    require(len(checks) == int(abs(peak - 3.6e6) <= 180000), "Refinement budget")
    value = "above" if peak >= 3.6e6 else "below"
    if checks:
        fine = checks[0]["peak_Pa"]
        require(checks[0]["h_m"] == 0.011 and 0 < fine < np.inf, "Invalid finer solve")
        if (peak >= 3.6e6) != (fine >= 3.6e6):
            value = "changed_side"
        elif abs(fine - 3.6e6) <= abs(peak - fine):
            value = "unresolved"
    require(value == row["resolution"], "Unreported mesh conflict")
    return "reference" if value in ("above", "below") else "deferred"


def fields(row, point):
    if row["status"] == "deferred":
        require("fields" not in row and "probes_m" not in row, "Unexpected deferred fields")
        return None
    f = {k: np.asarray(v) for k, v in row["fields"].items()}
    require(
        set(f) == {"vm", "u"}
        and f["vm"].shape == (1, 192)
        and f["u"].shape == (2, 192)
        and all(np.isfinite(v).all() for v in f.values()),
        "Invalid fields",
    )
    np.testing.assert_allclose(row["probes_m"], coords(*point), atol=1e-12, rtol=0)
    peak = row["predicted_Pa"] if row["status"] == "direct" else row["calls"][0]["peak_Pa"]
    require(peak == f["vm"].max(), "Peak mismatch")
    return f


def work(out, spec, pin, timing):
    key = timing["block"]
    arm = timing["arm"]
    path = out / f"{key}-{arm}.jsonl"
    require(
        sha(path) == timing["sha256"] and timing["exit"] == 0, "Block incomplete or changed"
    )
    head, *rows, tail = lines(path)
    require(
        head["policy"] == pin and head["block"] == key and head["arm"] == arm, "Wrong block"
    )
    require(head["model_id"] == (spec["model_id"] if arm == "guarded" else None), "Wrong model")
    require(len(rows) == len(spec["blocks"][key]), "Truncated block")
    calls = [c for row in rows for c in row["calls"]]
    n = sum(c["h_m"] == 0.0175 for c in calls)
    require(
        tail["remaining"] == {"0.0175": len(rows) - n, "0.011": len(rows) - len(calls) + n},
        "Budget mismatch",
    )
    wall = timing["wall_seconds"]
    require(
        np.isfinite(wall)
        and tail["peak_rss"] > 0
        and np.isfinite(tail["cpu_seconds"])
        and tail["cpu_seconds"] > 0
        and head["initialization"] >= 0
        and wall
        >= tail["service_seconds"]
        >= head["initialization"] + sum(row["seconds"] for row in rows)
        > 0,
        "Timing mismatch",
    )
    require(
        all(
            row["seconds"] > 0
            and row["seconds"] >= sum(c["seconds"] for c in row["calls"])
            and all(c["seconds"] > 0 for c in row["calls"])
            for row in rows
        ),
        "Missing call timings",
    )
    measure = {
        "wall_s": wall,
        "service_s": tail["service_seconds"],
        "cpu_s": tail["cpu_seconds"],
        "first_case_s": rows[0]["seconds"],
        "median_following_s": float(np.median([r["seconds"] for r in rows[1:]])),
        "rss_MiB": tail["peak_rss"] / {"bytes": 2**20, "KiB": 2**10}[tail["rss_unit"]],
        "medium": n,
        "finer": len(calls) - n,
        "bytes": path.stat().st_size,
    }
    return measure, rows


def cohort(keys, results, spec, pin, bound, signature):
    measurements = {}
    decisions, expected, details = [], [], []
    independent = {}
    for key in keys:
        (base, baseline), (trial, guarded) = (results[key, k] for k in ("fem", "guarded"))
        measurements[key] = {
            "fem": base,
            "guarded": trial,
            "ratio": base["wall_s"] / trial["wall_s"],
        }
        for point, a, b in zip(spec["blocks"][key], baseline, guarded, strict=True):
            require(point == a["geometry_m"] == b["geometry_m"], "Changed geometry")
            request = {
                "radius": np.array(point[:1]),
                "spacing": np.array(point[1:]),
                "probes": coords(*point)[None],
            }
            request_id = signature.request_id(request)
            d = b["decision"]
            require(
                a["request_id"] == b["request_id"] == d["request_id"] == request_id,
                "Changed request identity",
            )
            require(
                d["model_id"] == spec["model_id"] and d["policy_id"] == pin, "Policy mismatch"
            )
            require(side(a) == a["status"] and b["status"] == d["status"], "Status mismatch")
            y, estimate = fields(a, point), fields(b, point)
            peak = b["predicted_Pa"]
            delta = 0.08 * bound
            lo, hi = peak / (1 + delta), peak / (1 - delta)
            np.testing.assert_allclose([lo, hi], b["interval_Pa"], atol=0, rtol=1e-13)
            clear = hi < 3.6e6 or lo >= 3.6e6
            require(peak > 0 and np.isfinite(peak), "Invalid predicted peak")
            require(clear == (b["status"] == "direct"), "Wrong screening choice")
            require((not b["calls"]) == clear, "Unreported FEM calls")
            obj = {
                "request": request_id,
                "status": d["status"],
                "screen": b["resolution"],
                "baseline": a["resolution"],
                "same_side": a["resolution"] == b["resolution"],
            }
            if clear:
                require(b["resolution"] in ("above", "below"), "No predicted side")
                require((peak >= 3.6e6) == (b["resolution"] == "above"), "Wrong direct answer")
                if y is None:
                    independent[request_id] = None
                else:
                    scores = ratios(y, estimate)
                    obj.update(score=max(scores.values()), driver=max(scores, key=scores.get))
                    independent[request_id] = obj["same_side"] and obj["score"] <= 1
            else:
                require(
                    side(b) == b["status"] == a["status"] and obj["same_side"],
                    "Fallback mismatch",
                )
                for original, ref in zip(a["calls"], b["calls"], strict=True):
                    np.testing.assert_allclose(
                        ref["peak_Pa"], original["peak_Pa"], rtol=1e-6, atol=0.1
                    )
                if y is not None:
                    for name, atol in (("u", 1e-12), ("vm", 0.1)):
                        np.testing.assert_allclose(
                            y[name], estimate[name], atol=atol, rtol=1e-6
                        )
            decisions.append(d)
            details.append(obj)
            expected.append(request_id)
    routing = learning.audit_field_decisions(
        decisions, expected_requests=expected, direct_checks=independent
    )
    sums = {
        arm: {
            name: sum(m[arm][name] for m in measurements.values())
            for name in ("wall_s", "service_s", "cpu_s", "medium", "finer", "bytes")
        }
        for arm in ("fem", "guarded")
    }
    speed = sums["fem"]["wall_s"] / sums["guarded"]["wall_s"]
    scores = [obj["score"] for obj in details if "score" in obj]
    within = sum(x <= bound for x in scores)
    resolution = routing["direct_checks"]
    scientific = (
        not resolution["misses"]
        and not resolution["inconclusive"]
        and not resolution["unreviewed"]
        and not routing["counts"]["failed"]
        and routing["complete"]
    )
    return {
        "routing": routing,
        "blocks": measurements,
        "cost": sums,
        "raw_wall_ratio": speed,
        "decision_and_field_checks": scientific,
        "direct_scored": len(scores),
        "direct_max_ratio": max(scores, default=None),
        "direct_inside_calibrated_bound": within,
        "direct_bound_fraction": within / len(scores) if scores else None,
        "direct_side_errors": sum(
            not item["same_side"] for item in details if item.get("score") is not None
        ),
        "rows": details,
    }


def audit(out, data, expected):
    plan = json.loads((out / "plan.json").read_bytes())
    pin = plan.pop("id")
    require(pin == expected == provenance.content_fingerprint(plan), "Changed plan")
    path = data / "calibration.json"
    require(sha(path) == plan["calibration_sha256"], "Changed calibration")
    receipt = json.loads(path.read_bytes())
    signature = learning.FieldSignature.from_summary(receipt["signature"])
    schedule = [
        (key, arm)
        for key, first in plan["first"].items()
        for arm in [first, "guarded" if first == "fem" else "fem"]
    ]
    measures = lines(out / "measures.jsonl")
    require(schedule == [(t["block"], t["arm"]) for t in measures], "Incomplete schedule")
    require(
        len(schedule) == 10 and set(plan["blocks"]) == {"1", "2", "3", "4", "challenge"},
        "Missing comparison",
    )
    results = {k: work(out, plan, pin, t) for k, t in zip(schedule, measures, strict=True)}
    groups = {
        name: cohort(keys, results, plan, pin, receipt["calibration"]["bound"], signature)
        for name, keys in [("regular", "1234"), ("challenge", ["challenge"])]
    }
    regular = groups["regular"]
    guard = groups["challenge"]
    require(
        regular["routing"]["planned"] == 72 and guard["routing"]["planned"] == 8,
        "Unexpected cohort sizes",
    )
    require(
        len({r["request"] for grp in groups.values() for r in grp["rows"]}) == 80,
        "Duplicate study requests",
    )
    eligibility = {
        "matching_answers": all(g["decision_and_field_checks"] for g in groups.values()),
        "direct_field_coverage": (regular["direct_bound_fraction"] or 0) >= 0.90,
        "regular_direct_fraction": regular["routing"]["direct_fraction"] >= 0.70,
        "regular_wall_ratio": regular["raw_wall_ratio"] >= 2,
        "all_challenge_requests_reviewed": guard["routing"]["reference_calls"] == 8,
    }
    return {
        "protocol": pin,
        "measures_sha256": sha(out / "measures.jsonl"),
        "regular_online_gates": eligibility,
        "eligible": all(eligibility.values()),
        **groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("expected")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = audit(args.out, args.data, args.expected)
    with args.report.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    for k in ("regular", "challenge"):
        g = result[k]
        print(k, g["routing"]["counts"], g["raw_wall_ratio"], g["decision_and_field_checks"])
    raise SystemExit(0 if result["eligible"] else 1)


if __name__ == "__main__":
    main()
