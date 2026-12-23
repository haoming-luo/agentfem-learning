"""Separate spacing sensitivity from basis truncation at fixed physical loads."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

from reflection_audit import PAIRS, normalize
from ring_audit import audit


def cell(record):
    settings, widths, spacing, scale = normalize(record)
    problem = settings["fixed"][0]["metadata"]["scientific_problem"]
    if problem["metadata"]["neural_representation"] != "elastic_sheet_potentials":
        raise ValueError("Compare elastic-sheet fields only.")
    order = problem["metadata"].pop("sheet_order", 2)
    modes = record["metadata"]["tip_enrichment"]
    if (
        modes["parameterization"] != "trainable_segment_potentials"
        or modes.get("sheet_order", 2) != order
        or modes["crack_ids"] != ["left", "right"]
        or len(modes["amplitudes"]) != 2
        or any(len(block) != order for block in modes["amplitudes"])
    ):
        raise ValueError("Inconsistent segment mode count.")
    return settings, widths, spacing, scale, order


def interaction(rows):
    """Resolve inner and outer tips, retaining the sign of each contrast."""
    entries = {row["tip_id"]: row for row in rows}
    if len(rows) != 4 or entries.keys() != PAIRS.keys():
        raise ValueError("Four distinct tips required.")
    gaps = {}
    for side, inner, outer in (("left", "end", "start"), ("right", "start", "end")):
        a, b = entries[side + ":" + inner], entries[side + ":" + outer]
        predicted = a["actual_k_i"] - b["actual_k_i"]
        expected = a["expected_k_i"] - b["expected_k_i"]
        if not isfinite(predicted) or not 0 < expected < float("inf"):
            raise ValueError("Invalid inner minus outer opening contrast.")
        gaps[side] = {
            "reference": expected,
            "predicted": predicted,
            "relative_error": abs(predicted - expected) / expected,
        }
    return gaps


def evaluate(paths):
    records = {}
    fixed = None
    for path in paths:
        raw = json.loads(path.read_bytes())
        settings, widths, spacing, scale, order = cell(raw)
        if fixed is None:
            fixed = settings, widths, scale
        if (
            settings != fixed[0]
            or not all(
                isclose(a, b, rel_tol=1e-12) for a, b in zip(widths, fixed[1], strict=True)
            )
            or scale != fixed[2]
            or (spacing, order) in records
        ):
            raise ValueError("Change only spacing and order; use each combination once.")
        records[spacing, order] = path, raw
    spacings = sorted({s for s, _ in records})
    orders = sorted({n for _, n in records})
    if min(len(spacings), len(orders)) < 2 or len(records) != len(spacings) * len(orders):
        raise ValueError("Provide the full spacing by order grid.")
    rows = []
    for (spacing, order), (path, raw) in sorted(records.items()):
        check = audit(path)
        if raw["provenance_seal"]["seal_id"] != check["source_seal"]:
            raise ValueError("Result changed during audit.")
        original = raw["metadata"]["published_benchmark"]["tips"]
        shifted = check["shifted"]["tips"]
        gaps = {"original": interaction(original), "shifted": interaction(shifted)}
        quantities = {q["name"]: q["value"] for q in raw["quantity_records"]}
        rows.append(
            {
                "half_spacing": spacing,
                "sheet_order": order,
                "face_traction": quantities["relative_crack_face_traction_error"],
                "max_sif_error": max(max(row["relative_errors"]) for row in original + shifted),
                "max_contrast_error": max(
                    g["relative_error"] for ring in gaps.values() for g in ring.values()
                ),
                "contrast": gaps,
                "replay": check,
            }
        )
    return {
        "all_fields_accepted": all(row["replay"]["consistent"] for row in rows),
        "half_lengths": fixed[1],
        "reference_scale": fixed[2],
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.manifest)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(encoded + "\n")
    for row in result["rows"]:
        print(
            row["half_spacing"],
            row["sheet_order"],
            row["max_sif_error"],
            row["face_traction"],
            row["max_contrast_error"],
            row["replay"]["consistent"],
        )
    raise SystemExit(0 if result["all_fields_accepted"] else 1)
