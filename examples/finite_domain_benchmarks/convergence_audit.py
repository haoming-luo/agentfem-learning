"""Audit one-factor slices from sealed finite-domain benchmark runs."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

from ring_audit import audit

from agentfem_learning.neural_fields import xdem


def controls(record):
    metadata = record["metadata"]
    spec = deepcopy(metadata["specification"])
    training = dict(metadata["training"])
    counts = spec["integration"]
    n = counts["training"]["count"]
    variant = counts["training"]["seed"] - 2026
    if variant not in (0, 1, 2):
        raise ValueError("Unknown quadrature variant.")
    for rule in [counts["training"], counts["validation"], *counts["refinements"]]:
        rule["count"] /= n
        rule["seed"] -= variant
    spec["sampling"][0]["count"] /= n
    spec["sampling"][0]["seed"] -= variant
    return {
        "integration": n,
        "quadrature": variant,
        "network": tuple(training.pop("hidden_layers")),
        "seed": training.pop("seed"),
        "fixed": (spec, training, metadata["provider_version"]),
    }


def reduce_case(axis, level, check, reports):
    tips = {
        r["tip_id"]: {
            "k_i": r["K_I"],
            "k_ii": r["K_II"],
            "j_integral": r["J"],
            "path_variation": r["path_variation"],
        }
        for r in reports
    }
    if len(tips) != len(reports):
        raise ValueError("Repeated tip identity.")
    return xdem.XDEMConvergenceCase(
        axis,
        str(level),
        {"seal": check["source_seal"]},
        {},
        tips,
        field_accepted=check["consistent"],
    )


def evaluate(base, alternatives):
    records = {}
    checks = {}
    cases = []
    for path in dict.fromkeys([base, *(p for paths in alternatives.values() for p in paths)]):
        record = json.loads(path.read_bytes())
        check = audit(path)
        if record["provenance_seal"]["seal_id"] != check["source_seal"]:
            raise ValueError("Source changed during audit.")
        records[path] = record
        checks[path] = check
    fixed = controls(records[base])
    for axis, paths in alternatives.items():
        levels = {}
        grids = set()
        for path in [base, *paths]:
            values = controls(records[path])
            level = values.pop(axis)
            if any(fixed[k] != v for k, v in values.items()) or level in levels:
                raise ValueError(f"{path}: expected only a distinct {axis} setting.")
            levels[level] = path
            if axis in ("quadrature", "integration"):
                topology = records[path]["metadata"]["quadrature_topology"]
                grid = topology["training"]["fingerprint"]
                if not grid or grid in grids:
                    raise ValueError(f"{path}: repeated training grid on {axis} axis.")
                grids.add(grid)
        for level, path in sorted(levels.items()):
            original = records[path]["metadata"]["stress_intensity"]["reports"]
            cases.append(reduce_case(axis, level, checks[path], original))
    for label, reports in (
        ("original", records[base]["metadata"]["stress_intensity"]["reports"]),
        ("shifted", checks[base]["reports"]["reports"]),
    ):
        cases.append(reduce_case("rings", label, checks[base], reports))
    reference = checks[base]["shifted"]["reference"]
    report = xdem.XDEMMultiAxisConvergenceReport(
        tuple(cases), required_tip_ids=tuple(reference["expected"])
    ).summary()
    return {
        "consistent": report["status"] == "accepted"
        and all(c["consistent"] for c in checks.values()),
        "reference": reference,
        "convergence": report,
        "ring_checks": list(checks.values()),
    }


def write_tip_table(summary, path):
    """Export comparisons including failed fields and repeated baselines."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(
            (
                "axis",
                "level",
                "seal",
                "tip_id",
                "K_I",
                "K_II",
                "J",
                "path_variation",
                "field_accepted",
                "study_consistent",
            )
        )
        for case in summary["convergence"]["cases"]:
            for name, row in case["tips"].items():
                table.writerow(
                    (
                        case["axis"],
                        case["level"],
                        case["controls"]["seal"],
                        name,
                        row["k_i"],
                        row["k_ii"],
                        row["j_integral"],
                        row["path_variation"],
                        case["field_accepted"],
                        summary["consistent"],
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    axes = ("network", "integration", "seed")
    for axis in axes:
        parser.add_argument("--" + axis, type=Path, nargs="+", required=True)
    parser.add_argument("--quadrature", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tips-csv", type=Path)
    args = parser.parse_args()
    if args.quadrature:
        axes += ("quadrature",)
    summary = evaluate(args.base, {key: getattr(args, key) for key in axes})
    encoded = json.dumps(summary, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    if args.tips_csv:
        write_tip_table(summary, args.tips_csv)
    for row in summary["convergence"]["axes"]:
        print(row["axis"], row["status"], row["maximum_change"])
    raise SystemExit(0 if summary["consistent"] else 1)
