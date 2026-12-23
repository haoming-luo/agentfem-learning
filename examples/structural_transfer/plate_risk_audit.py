# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Check a fixed-size prospective plate screen, without invoking a model or FEM."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from agentfem import campaigns, learning, provenance
from plate_online_audit import coords, ratios, require, sha

LEVEL = 3.6e6
MARGIN = 180000
BLOCK = 40
SIZE = 480
SEED = 12231201


def pinned(path, expected):
    require(sha(path) == expected, f"Changed {path.name}")
    return json.loads(path.read_bytes())


def checked_fields(row):
    fields = {}
    for name, width in (("u", 2), ("vm", 1)):
        value = np.asarray(row[name])
        require(
            value.shape == (width, 192)
            and value.dtype.kind == "f"
            and np.isfinite(value).all(),
            f"Invalid {name} field",
        )
        fields[name] = value
    require(
        fields["u"][0].mean() > 0 and fields["vm"].min() >= 0 and fields["vm"].max() > 0,
        "Nonphysical plate response",
    )
    return fields


def references(folder, rows, h, pin, code_hash):
    report = json.loads((folder / "report.json").read_bytes())
    inputs = report["scientific_inputs"]
    declared = inputs["record"]["declared"]
    require(
        report["valid"] is True
        and inputs["complete"] is True
        and declared["protocol"] == {"h": h, "load_Pa": 1e6, "plan": pin}
        and declared["solver"]["sha256"] == code_hash,
        "Changed physics or plan",
    )
    records = campaigns.read_records(folder)
    require(len(rows) == len(records), "Incomplete reference cohort")
    fields = []
    for parameters, record in zip(rows, records, strict=True):
        require(
            not record.reused
            and parameters == [record.case.parameters[k] for k in ("radius", "spacing")],
            "Reused or reordered reference",
        )
        data = record.outcome.provenance
        np.testing.assert_allclose(
            np.array(data["points"]).T, coords(*parameters), rtol=0, atol=1e-12
        )
        y = checked_fields(data)
        require(record.outcome.outputs["peak"] == y["vm"].max(), "Wrong peak")
        fields.append(y)
    return fields


def resolved(peak, finer):
    require(
        0 < peak < math.inf and (finer is not None) == (abs(peak - LEVEL) <= MARGIN),
        "Refinement obligation",
    )
    if finer is not None:
        require(0 < finer < math.inf, "Invalid reference refinement")
        if (peak >= LEVEL) != (finer >= LEVEL):
            return "changed_side"
        if abs(finer - LEVEL) <= abs(peak - finer):
            return "unresolved"
    return "above" if peak >= LEVEL else "below"


def block(folder, index, pin, rows, seal, code_hash):
    inventory = pinned(folder / "seal.json", seal)
    existing = {
        p.relative_to(folder).as_posix(): sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p != folder / "seal.json"
    }
    require(existing == inventory, "Changed block")
    info = json.loads((folder / "observed.json").read_bytes())
    require(info["block"] == index and info["plan"] == pin, "Wrong block")
    medium = references(folder / "medium", rows, 0.0175, pin, code_hash)
    peaks = [float(v["vm"].max()) for v in medium]
    ids = [i for i, a in enumerate(peaks) if abs(a - LEVEL) <= MARGIN]
    fine = (
        references(folder / "fine", [rows[k] for k in ids], 0.011, pin, code_hash)
        if ids
        else []
    )
    second = [float(v["vm"].max()) for v in fine]
    require(
        info["medium"] == peaks and info["additional"] == ids and info["fine"] == second,
        "Unexpected reference peaks",
    )
    finer = dict(zip(ids, second, strict=True))
    sides = [resolved(a, finer.get(i)) for i, a in enumerate(peaks)]
    medium_cost, fine_cost = info["medium_seconds"], info["fine_seconds"]
    require(
        type(medium_cost) is float
        and 0 < medium_cost < math.inf
        and type(fine_cost) is float
        and 0 <= fine_cost < math.inf
        and bool(ids) == (fine_cost > 0),
        "Reference cost",
    )
    seconds = medium_cost + fine_cost
    return medium, sides, len(ids), seconds


def requests(plan, frozen):
    source = dict(frozen)
    seal = source.pop("plan_id")
    require(
        source.pop("status") == "frozen" and provenance.content_fingerprint(source) == seal,
        "Changed calibration plan",
    )
    signature = learning.FieldSignature.from_summary(frozen["signature"])
    cal = frozen["calibration"]
    ids = []
    proposals = []
    decisions = []
    rng = np.random.Generator(np.random.PCG64(SEED))
    expected = rng.uniform([0.15, 1.0], [0.35, 1.6], size=(SIZE, 2)).tolist()
    require(plan["geometries"] == expected, "Not the registered IID draw")
    seen = {key for part in frozen["partitions"].values() for key in part}
    physical = {f"{r:.10f}-{d:.10f}" for r, d in expected}
    require(len(physical) == SIZE and physical.isdisjoint(seen), "Repeated geometry")
    policy = provenance.content_fingerprint(
        {k: plan[k] for k in ("protocol", "source", "calibration")}
    )
    require(policy == plan["policy"], "Changed policy")
    index = np.arange(192)
    left, right = index < 24, (index >= 96) & (index < 120)
    regions = {"left_inner": left, "right_inner": right, "outer": ~(left | right)}
    for (r, d), row in zip(expected, plan["predictions"], strict=True):
        key = signature.request_id(
            {"radius": np.array([r]), "spacing": np.array([d]), "probes": coords(r, d)[None]}
        )
        y = checked_fields(row)
        decision = row["decision"]
        interval = learning.calibrated_peak_interval(
            y["vm"][None],
            field="vm",
            model_id=plan["model"],
            calibration=cal,
            expected_calibration=plan["calibration"],
            regions=regions,
        )[0]
        direct = interval[1] < LEVEL or interval[0] > LEVEL
        require(
            interval.tolist() == row["interval"]
            and decision["request_id"] == key
            and decision["policy_id"] == policy
            and decision["model_id"] == plan["model"]
            and decision["reference_id"] is None
            and decision["status"] == ("direct" if direct else "deferred"),
            "Unexpected decision",
        )
        ids.append(key)
        proposals.append(y)
        decisions.append(decision)
    require(
        ids == plan["requests"]
        and plan["audit"] == learning.audit_field_decisions(decisions, expected_requests=ids),
        "Changed request ledger",
    )
    return proposals, decisions


def compare(predicted, actual, verdict):
    errors = ratios(actual, predicted)
    score = max(errors.values())
    above = predicted["vm"].max() >= LEVEL
    if verdict in ("changed_side", "unresolved"):
        return score, None, None
    require(verdict in ("above", "below"), "Invalid verdict")
    same = bool(above == (verdict == "above"))
    return score, same, bool(same and score <= 1.0)


def audit(folder, calibration, pin, receipt, *, parent=None):
    plan = pinned(folder / "plan.json", pin)
    complete = pinned(folder / "complete.json", receipt)
    frozen = json.loads(calibration.read_bytes())
    # Early research drivers pinned the parent plan; the portable example
    # pins the bytes of calibration.json directly. Both check the inner seal.
    if parent is None:
        expected = plan["source"]
    else:
        protocol = json.loads(parent.read_bytes())
        require(
            protocol.pop("id") == plan["source"] == provenance.content_fingerprint(protocol),
            "Changed parent plan",
        )
        expected = protocol["calibration_sha256"]
    require(sha(calibration) == expected, "Changed source bytes")
    proposals, decisions = requests(plan, frozen)
    block_count = SIZE // BLOCK
    require(
        len(complete["receipts"]) == block_count and complete["plan"] == pin,
        "Expected all blocks",
    )
    actual, sides = [], []
    fine, seconds = 0, 0.0
    for i, seal in enumerate(complete["receipts"]):
        ref, verdicts, calls, dt = block(
            folder / "blocks" / f"{i:02d}",
            i,
            pin,
            plan["geometries"][i * BLOCK : i * BLOCK + BLOCK],
            seal,
            plan["files"]["case.py"],
        )
        actual.extend(ref)
        sides.extend(verdicts)
        fine += calls
        seconds += dt
    require(seconds <= complete["wall_s"] < math.inf, "Inconsistent review cost")
    checks, samples = {}, []
    bound = frozen["calibration"]["bound"]
    for y, a, v, d in zip(proposals, actual, sides, decisions, strict=True):
        score, same, passed = compare(y, a, v)
        direct = d["status"] == "direct"
        if direct:
            checks[d["request_id"]] = passed
        samples.append(
            {
                "request": d["request_id"],
                "direct": direct,
                "verdict": v,
                "same_side": same,
                "score": score,
            }
        )
    summary = learning.audit_field_decisions(
        decisions, expected_requests=plan["requests"], direct_checks=checks, iid_confidence=0.95
    )
    bounds = summary["iid_miss_limits"]

    def metrics(sub):
        return {
            "n": len(sub),
            "sides": dict(Counter(v["verdict"] for v in sub)),
            "wrong_side": sum(v["same_side"] is False for v in sub),
            "field_failures": sum(v["score"] > 1 for v in sub),
            "max_normalized_error": max((v["score"] for v in sub), default=None),
            "calibrated_coverage": sum(v["score"] <= bound for v in sub) / len(sub)
            if sub
            else None,
        }

    raw = metrics(samples)
    direct = metrics([v for v in samples if v["direct"]])
    gates = {
        "direct_fraction": summary["direct_fraction"] >= 0.7,
        "misses": summary["direct_checks"]["resolved"] == direct["n"] > 0
        and not summary["direct_checks"]["misses"],
        "both_upper_limits": bounds["status"] == "computed"
        and max(bounds[k]["upper"] for k in ("among_direct", "among_planned")) < 0.01,
        "raw_probes": raw["field_failures"] == 0,
        "raw_coverage": raw["calibrated_coverage"] >= 0.9,
        "direct_coverage": (direct["calibrated_coverage"] or 0.0) >= 0.9,
    }
    return {
        "plan": pin,
        "completion": receipt,
        "audit": summary,
        "raw": raw,
        "direct": direct,
        "reference_audit": {
            "medium": SIZE,
            "fine": fine,
            "seconds": seconds,
            "wall_s": complete["wall_s"],
        },
        "gates": gates,
        "study_passed": all(gates.values()),
        "rows": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("plan")
    parser.add_argument("receipt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", type=Path, help="Only for a study pinned to a parent plan.")
    args = parser.parse_args()
    result = audit(args.folder, args.calibration, args.plan, args.receipt, parent=args.parent)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result["gates"]))
    raise SystemExit(0 if result["study_passed"] else 2)
