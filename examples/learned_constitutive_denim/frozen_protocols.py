"""Blind protocol extension for every accepted, frozen cohort fit (no re-fit)."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from agentfem.provenance import content_fingerprint
from cohort_audit import cohorts, protocol_conflicts
from coupon_comparison import load_samples, stress_history
from cyclic_transfer import recovery_history

from agentfem_learning.learned_constitutive.experimental import uniaxial_stress_metrics

EXTRA = ("LP5", "LP6", "LP8")


def check_selection(entry, selection, fit):
    """Check prior validation evidence before requesting a new test protocol."""
    keys = (
        "selected",
        "partitions",
        "validation",
        "tolerance",
        "limits",
        "candidate_ids",
        "development_id",
    )
    decision = {key: selection[key] for key in keys}
    if not (
        selection.get("validation_only") is True
        and selection.get("held_out_loaded") is False
        and selection.get("held_out") is None
        and content_fingerprint(decision)
        == entry["selection_id"]
        == selection["selection_id"]
        == fit["selection_id"]
        and all(selection[k] == fit[k] for k in (*keys, "fits"))
        and fit["held_out_loaded"] is True
        and fit["held_out_id"]
    ):
        raise ValueError("Selection receipt and confirmed model differ.")


def planned_reference(rows, entry, report, *, protocols=EXTRA):
    if not (
        entry["passed"] is True
        and report["stress_gate_passed"] is True
        and report["passed"] is True
        and report["tolerance"] == 0.05
        and report["selected"] == entry["selected"]
        and report["coordinate"] == "sample_index"
        and report["travel_limit"] == 0.08
        and report["section"] == entry["source"]
        and report["series"] == Path(entry["folder"]).name
    ):
        raise ValueError("Expected a matching accepted model with the original controls.")
    samples = [
        r
        for r in rows
        if r["source"] == entry["source"]
        and str(Path(r["file"]).parent) == entry["folder"]
        and r["lp"] in protocols
    ]
    if {r["lp"] for r in samples} != set(protocols):
        raise ValueError(f"Incomplete {'/'.join(protocols)} coverage.")
    involved = set(report["sources"]) | {r["hidden_index"] for r in samples}
    if involved.intersection(protocol_conflicts(rows)):
        raise ValueError("Conflicting loading protocol in frozen or additional specimens.")
    seen = {r["id"] for r in rows if r["hidden_index"] in report["sources"] and r["id"]}
    if any(r["hidden_index"] in report["sources"] or r["id"] in seen for r in samples):
        raise ValueError("Requested a previously accessed specimen.")
    return samples


def evaluate(root, audit, *, protocols=EXTRA):
    with (root / "Overall_Summary_2022-08-30_v1-0-0.csv").open(encoding="utf-8-sig") as stream:
        index = list(csv.DictReader(stream))
    results = []
    summary = json.loads((audit / "summary.json").read_bytes())
    for expected, entry in zip(cohorts(index), summary, strict=True):
        if (entry["source"], entry["folder"]) != (expected["source"], expected["folder"]):
            raise ValueError("Original cohort order or coverage differs from the pinned plan.")
        if not entry["passed"]:
            continue
        raw = (audit / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry.get("fit_sha256"):
            raise ValueError("Missing or changed frozen fit digest.")
        fit = json.loads(raw)
        if "selection_id" in fit or "selection_id" in entry:
            check_selection(
                entry, json.loads((audit / entry["selection_file"]).read_bytes()), fit
            )
        if fit["partitions"] != expected["split"]:
            raise ValueError("Frozen fit partitions differ from the cohort plan.")
        expected_ids = {key for ids in expected["split"].values() for key in ids}
        if (
            set(fit["sources"]) != expected_ids
            or set(fit["sample_fingerprints"]) != expected_ids
        ):
            raise ValueError("Missing or unexpected original specimens.")
        plan = planned_reference(index, entry, fit, protocols=protocols)
        law = {"linear": stress_history, "recovery": recovery_history}[fit["selected"]]
        parameters = fit["fits"][fit["selected"]]["parameters"]
        samples = load_samples(
            root,
            specimen_ids=[r["hidden_index"] for r in plan],
            travel_limit=0.08,
            source=fit["section"],
            series=fit["series"],
            use_index=True,
            coordinate="sample_index",
        )
        metrics = {}
        hashes = set(fit["sources"].values())
        fingerprints = set(fit["sample_fingerprints"].values())
        for row, sample in zip(plan, samples, strict=True):
            if sample.source_sha256 in hashes or sample.sample_fingerprint in fingerprints:
                raise ValueError("Repeated specimen content.")
            if (
                sample.sample_id != row["hidden_index"]
                or sample.metadata["path"] != row["file"]
            ):
                raise ValueError("Loaded specimen does not match the plan.")
            hashes.add(sample.source_sha256)
            fingerprints.add(sample.sample_fingerprint)
            metrics[sample.sample_id] = {
                "protocol": row["lp"],
                "sha256": sample.source_sha256,
                "sample_fingerprint": sample.sample_fingerprint,
                **uniaxial_stress_metrics(sample, law(sample.strain, parameters)),
            }
        worst = max(s["stress_range_normalized_rmse"] for s in metrics.values())
        results.append(
            {
                "cohort": entry["file"],
                "fit_sha256": hashlib.sha256(raw).hexdigest(),
                "samples": metrics,
                "worst_nrmse": worst,
                "limits": fit["limits"],
                "passed": worst <= 0.05
                and all(
                    values[key] <= limit
                    for values in metrics.values()
                    for key, limit in fit["limits"].items()
                ),
            }
        )
    if not results:
        raise ValueError("No accepted fit to evaluate.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument(
        "--include-lp3",
        action="store_true",
        help="Require LP3 in addition to LP5, LP6 and LP8; do not replace any.",
    )
    args = parser.parse_args()
    path = args.audit / (
        "remaining_protocols.json" if args.include_lp3 else "additional_protocols.json"
    )
    if path.exists():
        raise FileExistsError(path)
    protocols = ("LP3", *EXTRA) if args.include_lp3 else EXTRA
    results = evaluate(args.data, args.audit, protocols=protocols)
    with path.open("x") as stream:
        json.dump(results, stream, allow_nan=False, indent=2)
    print([(r["cohort"], r["worst_nrmse"]) for r in results])
    raise SystemExit(0 if all(r["passed"] for r in results) else 1)
