"""Check a frozen spectrum on previously opened histories; no new labels or fit."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem.provenance import content_fingerprint
from spectrum_validation import digest, load_samples, response, save

from agentfem_learning.learned_constitutive.experimental import uniaxial_stress_metrics


def read(path):
    return json.loads(path.read_bytes())


def subdivide(strain, parameters, rates, n):
    # Insert points only on the piecewise-linear strain control; never
    # interpolate measured stress or count inserted points as measurements.
    if n == 1:
        return response(strain, parameters, rates)
    index = np.arange(len(strain))
    refined = np.interp(np.arange(n * (len(strain) - 1) + 1) / n, index, strain)
    return response(refined, parameters, rates)[::n]


def evaluate(data, prior, folder):
    plan = read(folder / "plan.json")
    if (
        digest(Path(__file__).with_name("spectrum_validation.py")) != plan["source"]
        or digest(Path(__file__).with_name("coupon_comparison.py")) != plan["loader"]
        or digest(prior / "summary.json") != plan["prior_screen"]
        or digest(prior / "plan.json") != plan["archive_plan"]
        or plan["limits"] != {"signed_work_relative_error": 0.05}
        or plan["tolerance"] != 0.05
    ):
        raise ValueError("Unexpected screening policy")
    old = {r["folder"]: r for r in read(prior / "summary.json") if r["passed"]}
    extra = {r["cohort"]: r for r in read(prior / "remaining_protocols.json")}
    results = []
    for entry in read(folder / "summary.json"):
        path = folder / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError("Changed validation receipt")
        report = read(path)
        decision = {
            k: report[k]
            for k in (
                "selected",
                "partitions",
                "validation",
                "tolerance",
                "limits",
                "candidate_ids",
                "development_id",
            )
        }
        if (
            report["selection_id"] != content_fingerprint(decision)
            or report["selected"] != entry["selected"]
            or report["held_out_loaded"]
            or not report["validation_only"]
        ):
            raise ValueError("Validation report changed")
        winner = report["selected"]
        if winner is None:
            continue
        if entry["folder"] not in old:
            raise ValueError("Refusing to open a new test cohort during replay")
        baseline = old[entry["folder"]]
        original = read(prior / baseline["file"])
        extension = extra[baseline["file"]]
        if (
            digest(prior / baseline["file"]) != extension["fit_sha256"]
            or extension["fit_sha256"] != baseline["fit_sha256"]
            or report["partitions"] != original["partitions"]
            or not original["held_out_loaded"]
        ):
            raise ValueError("Previous evaluation or split changed")
        fit = report["fits"][winner]
        if fit["rates"] != plan["rates"][winner]:
            raise ValueError("Spectrum mismatch")
        subset = original["partitions"]["held_out"]
        identities = {k: original["sample_fingerprints"][k] for k in subset}
        identities.update({k: v["sample_fingerprint"] for k, v in extension["samples"].items()})
        if set(identities) & report["sources"].keys() or len(identities) != len(subset) + len(
            extension["samples"]
        ):
            raise ValueError("Specimen overlap")
        rows = load_samples(
            data,
            specimen_ids=list(identities),
            travel_limit=plan["travel_limit"],
            source=entry["source"],
            series=Path(entry["folder"]).name,
            use_index=True,
            coordinate=plan["coordinate"],
        )
        if {r.sample_id: r.sample_fingerprint for r in rows} != identities:
            raise ValueError("Review only the exact previously opened histories")
        scores = {}
        for row in rows:
            series = {}
            previous = None
            for n in (1, 4, 16, 64):
                stress = subdivide(row.strain, fit["parameters_mpa"], fit["rates"], n)
                measures = uniaxial_stress_metrics(row, stress)
                series[str(n)] = {
                    "stress": measures["stress_range_normalized_rmse"],
                    "work": measures["signed_work_relative_error"],
                    "change_vs_previous": None
                    if previous is None
                    else float(np.linalg.norm(stress - previous) / np.linalg.norm(stress)),
                }
                previous = stress
            scores[row.sample_id] = {"file": row.metadata["path"], "levels": series}
        results.append(
            {
                "selection": report["selection_id"],
                "winner": winner,
                "fit": fit,
                "specimens": scores,
                "original_controls_met": all(
                    max(s["levels"]["1"]["stress"], s["levels"]["1"]["work"]) <= 0.05
                    for s in scores.values()
                ),
            }
        )
    if not results:
        raise ValueError("No previously opened cohort to review")
    return {
        "scope": "Retrospective only. No re-ranking or parameter update. Only n=1 uses the fitted integration scheme.",
        "source": digest(Path(__file__)),
        "summary": digest(folder / "summary.json"),
        "plan": digest(folder / "plan.json"),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "prior", "folder"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = evaluate(**vars(args))
    save(args.folder / "replay.json", result)
    for item in result["results"]:
        for key, value in item["specimens"].items():
            print(key, value["levels"]["1"], value["levels"]["64"])
