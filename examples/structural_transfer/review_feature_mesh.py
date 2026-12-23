# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Replay matched-point changes and check recorded mechanics; no solver imports."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np
from agentfem import provenance
from registered_probes import LEVELS, LOAD, SIZES, compare, score, stations
from review_probes import _matches
from review_probes import read as review_original

CELL_LIMIT = 140000


def requested_size(h):
    return {"size_min": h / 100, "size_max": h, "distance_min": 0.002, "distance_max": 0.2}


def baseline(path, seal):
    review_original(path, seal=seal)
    saved = provenance.read_verified_manifest(path, expected_seal=seal)
    return {k: v for k, v in saved["metadata"]["evidence"].items() if k.startswith("bracket_")}


def _scalar(value):
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError("Expected a finite real observation.")
    return value


def _mesh(record, size):
    area = size * (4 - size)
    if (
        type(record["cells"]) is not int
        or not 0 < record["cells"] <= CELL_LIMIT
        or record["metric"] != "simplex_mean_ratio"
        or not 0.1 <= _scalar(record["minimum_quality"]) <= 1.0
        or abs(_scalar(record["area_m2"]) - area) > 1e-10 * area
    ):
        raise ValueError("Mesh counts, quality or area failed.")
    return record["cells"]


def _resultant(values, magnitude):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError("Expected the two in-plane resultant components.")
    return float(np.hypot(_scalar(values[0]), _scalar(values[1]) - magnitude) / abs(magnitude))


def _diagnostics(size, h, level):
    law = level["sizing"]
    tags = law["point_tags"]
    if (
        law["kind"] != "gmsh_point_distance_threshold"
        or type(law["dimension"]) is not int
        or law["dimension"] != 2
        or len(tags) != 3
        or any(type(t) is not int or t <= 0 for t in tags)
        or sorted(set(tags)) != tags
        or any(_scalar(law[k]) != v for k, v in requested_size(h).items())
        or _scalar(level["graded_seconds_including_mesh"]) < 0
    ):
        raise ValueError("Inconsistent grading or runtime.")
    graded = _mesh(level["graded"], size)
    uniform = _mesh(level["uniform"], size)
    data = level["mechanics"]
    force = LOAD * size
    energy = _scalar(data["strain_energy"])
    work = _scalar(data["external_work"])
    residual = _scalar(data["energy_balance_error"])
    if energy <= 0 or abs(work - energy - residual) > 1e-12 * energy:
        raise ValueError("Inconsistent strain energy or external work.")
    checks = {
        "load": _resultant(data["external_force_resultant"], -force),
        "reaction": _resultant(data["reaction_force_resultant"], force),
        "equilibrium": _scalar(data["relative_force_balance_error"]),
        "relative_work": abs(residual) / energy,
    }
    if not all(0 <= v <= 1.0e-7 for v in checks.values()):
        raise ValueError("Recorded equilibrium or energy gate failed.")
    return {"cell_ratio": graded / uniform, "relative_errors": checks}


def assess(size, rows, levels):
    if size not in SIZES or len(rows) != len(LEVELS) or len(levels) != len(LEVELS):
        raise ValueError("Incomplete three-level bracket study.")
    diagnostics = [_diagnostics(size, h, row) for h, row in zip(LEVELS, levels, strict=True)]
    points, regions = stations("bracket", size)
    for x, u, vm in rows:
        if x.shape != points.shape or u.shape != points.shape or vm.shape != (len(points),):
            raise ValueError("Mismatched sample layout.")
    report = score("bracket", size, rows)
    return {
        "checks": diagnostics,
        "coarse_pair": compare(rows[1], rows[0], regions, pipe=False),
        "fine_pair": report["scores"][-1],
        "unresolved": report["unresolved"],
    }


def review(path, seal, *, prior, original_seal):
    saved = provenance.read_verified_manifest(path, expected_seal=seal)
    info = saved["metadata"]
    if (
        saved["name"] != "graded-feature-check"
        or saved["status"] != "completed"
        or info["prior_seal"] != original_seal
        or info["load_Pa"] != LOAD
        or tuple(info["grades_m"]) != LEVELS
        or not _matches(info["uniform"], baseline(prior, original_seal))
    ):
        raise ValueError("Unexpected comparison or reference.")
    if saved["artifacts"].get("attempts") != "attempts.jsonl":
        raise ValueError("Expected original attempt log.")
    with path.with_name("attempts.jsonl").open(encoding="utf-8") as stream:
        attempts = [json.loads(line) for line in stream]
    evidence = info["evidence"]
    if set(evidence) != {f"bracket_{round(s * 10000)}" for s in SIZES}:
        raise ValueError("Unexpected geometry set.")
    output = {}
    expected_log = []
    for size in SIZES:
        key = f"bracket_{round(size * 10000)}"
        filename = key + ".npz"
        if saved["artifacts"][key] != filename:
            raise ValueError("Unexpected sample artifact.")
        with np.load(path.with_name(filename), allow_pickle=False) as arrays:
            rows = list(zip(arrays["x"], arrays["u"], arrays["vm"], strict=True))
        levels = evidence[key]["levels"]
        report = assess(size, rows, levels)
        expected_log.extend(
            {"step": f"{key} h={h}", "diagnostics": row}
            for h, row in zip(LEVELS, levels, strict=True)
        )
        if not _matches(report, evidence[key]["report"]):
            raise ValueError("Stored gate differs from independent recomputation.")
        output[key] = {
            "uniform_unresolved": info["uniform"][key]["unresolved"],
            "graded_unresolved": report["unresolved"],
            "finest_cell_ratio": report["checks"][-1]["cell_ratio"],
        }
    if attempts != expected_log:
        raise ValueError("Attempt log does not match the declared solves.")
    totals = [
        q["value"]
        for q in saved["quantity_records"]
        if q["name"] == "unresolved_cases" and q["unit"] == "1"
    ]
    if totals != [sum(bool(e["graded_unresolved"]) for e in output.values())]:
        raise ValueError("Wrong count of unresolved cases.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--original-seal", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            review(args.manifest, args.seal, prior=args.prior, original_seal=args.original_seal)
        )
    )
