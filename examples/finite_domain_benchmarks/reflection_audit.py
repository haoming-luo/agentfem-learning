"""Compare independent left/right reflected unequal-slit opening solves."""

import argparse
import json
from math import isclose, isfinite, pi, sqrt
from pathlib import Path

from convergence_audit import controls
from ring_audit import audit

from agentfem_learning.neural_fields import xdem

PAIRS = {
    "left:start": "right:end",
    "left:end": "right:start",
    "right:start": "left:end",
    "right:end": "left:start",
}


def normalize(record):
    settings = controls(record)
    meta = settings["fixed"][0]["metadata"]
    meta.pop("scientific_fingerprint")
    problem = meta["scientific_problem"]
    if problem["name"] != "two_collinear_cracks_domain_limit":
        raise ValueError("Expected the two-slit opening benchmark.")
    bounds = problem["domain"]["bounds"]
    if bounds[0] != -bounds[1] or bounds[2] != -bounds[3]:
        raise ValueError("Expected a centered domain.")
    cracks = problem["cracks"].pop("cracks")
    widths = []
    centers = []
    for c, name in zip(cracks, ("left", "right"), strict=True):
        a, y = c["start"]
        b, z = c["end"]
        if c["crack_id"] != name or y or z or a >= b:
            raise ValueError("Expected ordered horizontal slits on the x-axis.")
        widths.append((b - a) / 2)
        centers.append((b + a) / 2)
    if not isclose(-centers[0], centers[1]) or isclose(*widths):
        raise ValueError("Expected symmetric centers and unequal lengths.")
    reference = problem["metadata"].pop("reference")
    calculated = xdem.collinear_pair_reference(*widths, centers[1])
    upper, lower, origin, rotation = problem["conditions"]
    stress = upper["value"][1]
    if (
        upper.get("boundary") != "top"
        or lower.get("boundary") != "bottom"
        or upper["kind"] != "traction"
        or lower["kind"] != "traction"
        or not (isfinite(stress) and stress > 0)
        or list(upper["value"]) != [0, stress]
        or list(lower["value"]) != [0, -stress]
        or list(origin["point"]) != [bounds[0], bounds[2]]
        or list(rotation["point"]) != [bounds[1], bounds[2]]
        or list(origin["value"]) != [0, 0]
        or list(rotation["value"]) != [None, 0]
    ):
        raise ValueError("Expected opposing tractions and the benchmark gauges.")
    scale = problem["metadata"]["reference_scale"]
    if (
        not isclose(scale, stress * sqrt(pi * min(widths)), rel_tol=1e-12)
        or reference["relative_tolerance"] != calculated.relative_tolerance
        or reference["normalization"] != calculated.normalization
        or set(reference["expected"]) != set(PAIRS)
    ):
        raise ValueError("Invalid opening reference scale or contract.")
    for tip in PAIRS:
        ki, kii = reference["expected"][tip]
        if not isclose(ki, calculated.expected[tip][0], rel_tol=1e-10) or kii != 0:
            raise ValueError("Reference does not match the slits.")
    return settings, widths, centers[1], scale


def compare(first, second, scale):
    def index(rows):
        indexed = {r["tip_id"]: r for r in rows}
        if len(rows) != 4 or indexed.keys() != PAIRS.keys():
            raise ValueError("Expected four distinct tips.")
        return indexed

    a, b = index(first), index(second)
    rows = {}
    for tip, mirror in PAIRS.items():
        x, y = a[tip], b[mirror]
        if not all(
            isfinite(v) and v > 0 for v in (x["J"], y["J"], x["K_I"], y["K_I"], scale)
        ) or not all(isfinite(r["K_II"]) for r in (x, y)):
            raise ValueError("Expected positive opening and release rate.")
        rows[tip] = {
            "mirror": mirror,
            "opening_difference": abs(x["K_I"] - y["K_I"]) / scale,
            "shear_magnitude": max(abs(x["K_II"]), abs(y["K_II"])) / scale,
            "release_difference": abs(x["J"] - y["J"]) / max(x["J"], y["J"]),
        }
    return rows


def evaluate(paths):
    first, second = records = [json.loads(p.read_bytes()) for p in paths]
    fixed, widths, spacing, scale = normalize(first)
    other, reverse, distance, _ = normalize(second)
    if fixed != other or widths != reverse[::-1] or spacing != distance:
        raise ValueError("Only reflection at fixed training and physics is allowed.")
    checks = [audit(p) for p in paths]
    for record, check in zip(records, checks, strict=True):
        if record["provenance_seal"]["seal_id"] != check["source_seal"]:
            raise ValueError("Source changed during replay.")
    original = compare(*(r["metadata"]["stress_intensity"]["reports"] for r in records), scale)
    shifted = compare(*(c["reports"]["reports"] for c in checks), scale)
    maxima = {
        metric: max(row[metric] for rows in (original, shifted) for row in rows.values())
        for metric in ("opening_difference", "shear_magnitude", "release_difference")
    }
    return {
        "consistent": all(c["consistent"] for c in checks) and max(maxima.values()) <= 0.02,
        "limit": 0.02,
        "maxima": maxima,
        "original": original,
        "shifted": shifted,
        "checks": checks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.manifest)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(encoded + "\n")
    print(result["consistent"], result["maxima"])
    raise SystemExit(0 if result["consistent"] else 1)
