"""Run the unchanged cyclic protocol on every complete series in Zenodo 6965147."""

import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from cyclic_transfer import compare_protocols

PROTOCOLS = {"fit": ("LP4", "LP2"), "validation": ("LP1", "LP7"), "held_out": ("LP9", "LP10")}


def cohorts(rows):
    """Plan by index metadata only. Include all repeats of every required protocol."""
    groups = defaultdict(lambda: defaultdict(list))
    required = {name for codes in PROTOCOLS.values() for name in codes}
    for row in rows:
        token = row["lp"]
        if token in required:
            key = row["source"], str(Path(row["file"]).parent)
            groups[key][token].append(row["hidden_index"])
    plan = []
    for (source, folder), codes in sorted(groups.items()):
        if set(codes) != required:
            continue
        split = {
            stage: [name for code in tokens for name in sorted(codes[code])]
            for stage, tokens in PROTOCOLS.items()
        }
        ids = [item for group in split.values() for item in group]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Ambiguous specimen in {folder}")
        plan.append({"source": source, "folder": folder, "split": split})
    return plan


def protocol_conflicts(rows):
    """Flag conflicting labels, never infer or rewrite a protocol from a name."""
    conflicts = {}
    for row in rows:
        declared = row["lp"]
        if not re.fullmatch(r"LP[0-9]+", declared):
            continue
        hints = {
            key: match[0].upper()
            for key, value in (("specimen", row["id"]), ("filename", Path(row["file"]).name))
            if (match := re.match(r"LP[0-9]+(?=$|[^a-zA-Z0-9])", value, re.IGNORECASE))
        }
        if any(code != declared for code in hints.values()):
            conflicts[row["hidden_index"]] = {"declared": declared, **hints}
    return conflicts


def quarantine(plan, entries, file_keys):
    """Flag both cohorts of duplicate members without opening held-out CSVs.

    A ZIP size/CRC pair is a screening signal, not a proof of identity.
    """
    occurrences = defaultdict(list)
    for index, entry in enumerate(plan):
        for stage, ids in entry["split"].items():
            for key in ids:
                occurrences[file_keys[entries[key]]].append((index, stage, key))
    duplicates = [items for items in occurrences.values() if len(items) > 1]
    return {i for items in duplicates for i, _, _ in items}, duplicates


def run(root, output, *, limits=None):
    index = root / "Overall_Summary_2022-08-30_v1-0-0.csv"
    if (
        hashlib.md5(index.read_bytes(), usedforsecurity=False).hexdigest()
        != "15411d5b67ffc6c87da78aa388f586b7"
    ):
        raise ValueError("Unexpected Zenodo index.")
    with index.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
        plan = cohorts(rows)
    if len(plan) != 25:
        raise ValueError("Unexpected protocol coverage.")
    with zipfile.ZipFile(root / "Clean_Data_v1-0-0.zip") as archive:
        keys = {m.filename: (m.CRC, m.file_size) for m in archive.infolist()}
    flagged, duplicates = quarantine(plan, {r["hidden_index"]: r["file"] for r in rows}, keys)
    conflicts = protocol_conflicts(rows)
    affected = {
        i: sorted({key for ids in entry["split"].values() for key in ids} & conflicts.keys())
        for i, entry in enumerate(plan)
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
    with (output / "quarantine.json").open("x") as stream:
        json.dump(duplicates, stream, indent=2)
    with (output / "protocol_conflicts.json").open("x") as stream:
        json.dump(conflicts, stream, indent=2)
    summary = []
    seen = set()
    for i, entry in enumerate(plan):
        if i in flagged or affected[i]:
            summary.append(
                {
                    "source": entry["source"],
                    "folder": entry["folder"],
                    "status": "quarantined",
                    "duplicate_member": i in flagged,
                    "conflicting_protocols": affected[i],
                    "test_loaded": False,
                    "passed": False,
                }
            )
            continue

        def compare(entry, **options):
            return compare_protocols(
                root,
                entry["source"],
                Path(entry["folder"]).name,
                entry["split"],
                use_index=True,
                coordinate="sample_index",
                limits=limits,
                **options,
            )

        report = compare(entry, validation_only=True)
        plan_path = output / f"selection-{i:02}.json"
        with plan_path.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        if report["selected"] is not None:
            report = compare(entry, frozen=json.loads(plan_path.read_bytes()))
        if any(str(Path(p).parent) != entry["folder"] for p in report["files"].values()):
            raise ValueError("Series lookup loaded a different material.")
        hashes = set(report["sources"].values())
        if seen & hashes:
            raise ValueError("Shared specimen content across cohorts.")
        seen.update(hashes)
        file = f"cohort-{i:02}.json"
        with (output / file).open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        row = {
            "status": "evaluated",
            "selection_id": report["selection_id"],
            "selection_file": plan_path.name,
            "file": file,
            "fit_sha256": hashlib.sha256((output / file).read_bytes()).hexdigest(),
            "source": entry["source"],
            "folder": entry["folder"],
            "validation": {k: v["worst_nrmse"] for k, v in report["validation"].items()},
            "selected": report["selected"],
            "test_loaded": report["held_out_loaded"],
            "held_out": None
            if report["held_out"] is None
            else report["held_out"]["worst_nrmse"],
            "passed": report["passed"],
        }
        summary.append(row)
        print(file, row["source"], row["selected"], row["held_out"], flush=True)
    with (output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--work-limit", type=float, help="Optional maximum relative signed-work error."
    )
    args = parser.parse_args()
    limits = (
        None if args.work_limit is None else {"signed_work_relative_error": args.work_limit}
    )
    rows = run(args.data, args.output, limits=limits)
    print("Passed both stages:", sum(row["passed"] for row in rows), "/", len(rows))
    raise SystemExit(0 if all(row["passed"] for row in rows) else 1)
