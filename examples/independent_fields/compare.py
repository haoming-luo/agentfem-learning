# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Review two FE sample tables; no FE, ML or external solver runtime required."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from question import GROUPS, POINTS, PUBLIC, SPEC, inputs, learning, provenance

LIMITS = {"worst_l2": 0.005, "peak_relative": 0.005}
SOURCES = ("agentfem", "external")
NEGATIVE = "swapped"
EXPECTED = {"agentfem": 3, "external": 3, NEGATIVE: 1}


def exact(request):
    px, py = np.pi * POINTS.T
    b = request["b"][:, None]
    return {"rise": 10 * np.sin(px) * (1 + 2 * b * np.cos(px)) * np.sin(py)}


def read(root, receipts):
    """Reviewer supplies pins separately; reject partial, mixed or repeated claims."""
    from agentfem import datasets

    if set(receipts) != set(EXPECTED):
        raise ValueError("Supply all three independent sets of fingerprints.")
    models = {}
    pins = set()
    expected_requests = planned_requests()
    for name, count in EXPECTED.items():
        group = receipts[name]
        if not isinstance(group, list) or len(group) != count:
            raise ValueError("Wrong number of level fingerprints.")
        models[name] = []
        solver = None
        for level, pin in enumerate(group, start=3 - count):
            if not isinstance(pin, str) or pin in pins:
                raise ValueError("A data fingerprint was repeated or missing.")
            pins.add(pin)
            data = datasets.ScientificFieldDataset.read(root / name / str(level))
            model = SPEC.bind_submission(data, expected_fingerprint=pin)
            if data.metadata.get("source") != "sampled_fields":
                raise ValueError("Require measurements, not a model runtime claim.")
            if frozenset(data.case_ids) != expected_requests:
                raise ValueError("Each level must contain exactly the public probes.")
            revision = data.metadata["revision"]
            if name == "agentfem":
                prefix, kind, nx, ny = "agentfem:", "quad-q1", 12, 10
            else:
                prefix, kind, nx, ny = "scikit-fem:", "tri-p1", 13, 11
            suffix = f":{kind}:{nx << level}x{ny << level}:v1"
            if name == NEGATIVE:
                suffix += ":swapped"
            if not revision.startswith(prefix) or not revision.endswith(suffix):
                raise ValueError("Wrong source, mesh or discretization for this comparison.")
            identity = revision.removesuffix(suffix)
            if solver is not None and solver != identity:
                raise ValueError("Do not change solver versions during refinement.")
            solver = identity
            models[name].append(model)
    return models


def planned_requests():
    return frozenset(SPEC.request_id(inputs((i,))) for i in PUBLIC)


def review(model, plan=None):
    def reference(ids):
        batch = inputs(ids)
        return ids, batch, exact(batch)

    return learning.evaluate_fields(
        models={"submitted": model},
        training_ids=GROUPS["training"],
        validation=reference(GROUPS["validation"]),
        calibration_ids=GROUPS["calibration"],
        test_ids=GROUPS["test"],
        partition_inputs={k: inputs(v) for k, v in GROUPS.items()},
        limits={"rise": LIMITS},
        objective=("rise", "worst_l2"),
        coverage=0.9,
        load_calibration=reference,
        load_test=reference if plan is not None else None,
        expected_plan=plan,
    )


def errors(target, samples):
    metrics = learning.sampled_field_errors(target, samples)["all"]
    return {
        **metrics,
        "max_absolute_K": float(np.max(np.abs(samples - target))),
        "within_limits": all(metrics[k] <= limit for k, limit in LIMITS.items()),
    }


def convergence(models):
    """Post-decision diagnostics only: use all 15 public cases, not a second test."""
    batch = inputs(PUBLIC)
    target = exact(batch)["rise"]
    rows = {}
    accepted = True
    fields = {name: [m(batch)["rise"] for m in models[name]] for name in SOURCES}
    for name, levels in fields.items():
        metrics = [errors(target, level) for level in levels]
        orders = []
        for first, second in pairwise(metrics):
            a, b = first["worst_l2"], second["worst_l2"]
            # Exact zeros cannot establish an observed order of discretization.
            orders.append(float(np.log2(a) - np.log2(b)) if min(a, b) > 0 else None)
        accepted &= (
            metrics[-1]["within_limits"] and orders[-1] is not None and orders[-1] >= 1.7
        )
        rows[name] = {"levels": metrics, "orders": orders}
    rows["between"] = [
        errors(u, v) for u, v in zip(fields["agentfem"], fields["external"], strict=True)
    ]
    rows["accepted"] = accepted and rows["between"][-1]["within_limits"]
    return rows


def save(directory, **metadata):
    from agentfem.results import SimulationResult

    directory.mkdir(parents=True)
    result = SimulationResult("independent-fields", metadata=metadata)
    path = result.write_manifest(directory / "result.json")
    check = provenance.verify_manifest(path)
    if not check.verified:
        raise ValueError("Local result manifest failed verification.")
    return check.seal_id


def freeze(models, directory, receipts):
    reviews = {name: review(levels[-1]) for name, levels in models.items()}
    seal = save(directory, reviews=reviews, receipts=receipts)
    ready = all(reviews[name]["status"] == "frozen" for name in SOURCES)
    ready &= reviews[NEGATIVE]["status"] == "no_candidate"
    return {
        "seal": seal,
        "ready": ready,
        "states": {k: r["status"] for k, r in reviews.items()},
    }


def confirm(models, directory, receipts, frozen, seal):
    record = provenance.read_verified_manifest(frozen / "result.json", expected_seal=seal)
    if record["name"] != "independent-fields" or record["status"] != "completed":
        raise ValueError("Expected a completed independent fields review.")
    meta = record["metadata"]
    if meta["receipts"] != receipts:
        raise ValueError("Cannot switch sources or grids after freeze.")
    digest = provenance.content_fingerprint
    for key, levels in models.items():
        planned = meta["reviews"][key]
        state = "no_candidate" if key == NEGATIVE else "frozen"
        if planned["status"] != state or digest(review(levels[-1])) != digest(planned):
            raise ValueError("All source reviews must still match the frozen plan.")
    reports = {key: review(models[key][-1], meta["reviews"][key]["plan_id"]) for key in SOURCES}
    diagnostics = convergence(models)
    passed = all(r["accepted"] for r in reports.values()) and diagnostics["accepted"]
    result_seal = save(
        directory,
        receipts=receipts,
        parent=seal,
        accepted=passed,
        diagnostics=diagnostics,
        **reports,
    )
    return {
        "seal": result_seal,
        "accepted": passed,
        "evaluations": {k: r["evaluation_id"] for k, r in reports.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    for name, count in EXPECTED.items():
        parser.add_argument("--" + name, nargs=count, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    if (args.seal is None) != (args.frozen is None) or args.seal == "":
        parser.error("Confirm with both --seal and --frozen.")
    if args.output.exists():
        parser.error("Choose a new local output directory.")
    receipts = {key: getattr(args, key) for key in EXPECTED}
    models = read(args.root, receipts)
    if args.frozen:
        report = confirm(models, args.output, receipts, args.frozen, args.seal)
    else:
        report = freeze(models, args.output, receipts)
    print(json.dumps(report))
    if not (report.get("accepted") or report.get("ready")):
        raise SystemExit(3)


if __name__ == "__main__":
    try:
        main()
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
