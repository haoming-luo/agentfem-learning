# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Run a prospective 6x6 → 7x7 heat review and rehearse a live release."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import datasets, learning, provenance, results
from review_protocol import (
    AMPLITUDE,
    BOUNDARY,
    DOMAIN,
    FIELD,
    LIMIT,
    LIVE,
    cloud,
    domain,
    exact,
    groups,
    inputs,
    problem,
    review,
    sine,
)

from agentfem_learning.neural_operators import load_operator


def _packed_domain(request):
    return domain(
        {
            **request["fields"],
            **request["parameters"],
            "source_points": request["input_geometry"].swapaxes(1, 2),
            "response_points": request["output_queries"].swapaxes(1, 2),
        }
    )


def control(spec, data):
    """Piecewise linear interpolation, with known amplitude scaling and BC."""
    from scipy.interpolate import RegularGridInterpolator

    width = data.parameters["plate_width"]
    levels = np.unique(width)
    if not np.array_equal(levels, [0.75, 0.85, 0.95, 1.05, 1.15, 1.25]):
        raise ValueError("Use the default, unrefined heat training set.")
    source = cloud(width, 6)
    amplitude = np.array([case["source_amplitude"] for case in data.case_metadata])
    for name in ("source_points", "response_points"):
        np.testing.assert_allclose(
            data.coordinates[name], source.swapaxes(1, 2), atol=1e-13, rtol=0
        )
    np.testing.assert_allclose(
        data.fields["heat_source"][:, 0], sine(source, width) * amplitude[:, None], rtol=1e-12
    )
    scaled = data.fields[FIELD][:, 0] * (AMPLITUDE / amplitude[:, None])
    samples = np.array([scaled[width == w].mean(axis=0) for w in levels]).reshape(-1, 6, 6)
    axis = np.r_[0, np.linspace(0.025, 0.975, 6), 1]
    interpolate = RegularGridInterpolator(
        (levels, axis, axis), np.pad(samples, ((0, 0), (1, 1), (1, 1)))
    )

    def predict(q):
        if not domain(q):
            raise ValueError("Outside control domain.")
        w = q["plate_width"][:, None]
        x, y = q["response_points"].transpose(1, 0, 2)
        return {FIELD: interpolate((w, x / w, y))[:, None, :]}

    return spec.bind(
        predict,
        signature=spec,
        revision=provenance.content_fingerprint(
            {
                "domain": DOMAIN,
                "recipe": "linear-fe-dirichlet-scaling-v1",
                "data": data.fingerprint,
            }
        ),
    )


def candidates(root, seal):
    spec = problem()
    archive = {
        k: datasets.ScientificFieldDataset.read(root / f"{v}_dataset")
        for k, v in (
            ("training", "training"),
            ("validation", "validation"),
            ("test", "query_test"),
        )
    }
    reserved = {float(x) for x in groups()["training"]}
    if any(not set(part.parameters["plate_width"]) <= reserved for part in archive.values()):
        raise ValueError("The declared exclusions do not cover the original partitions.")
    pins = {k: data.fingerprint for k, data in archive.items()}
    op = load_operator(
        root / "training/result.json",
        domain=_packed_domain,
        expected_seal=seal,
        expected_partitions=pins,
        device="cpu",
    )
    bound = op.bind(spec, boundary_encoding=BOUNDARY, domain_revision=DOMAIN)
    return {"gino": bound, "linear": control(spec, archive["training"])}, pins


def serve(directory, result, model, report):
    def positive(q, y):
        return bool((y[FIELD] >= 0).all())

    channel = learning.ModelReleases.create(
        directory / "heat.sqlite",
        project="heat",
        policy_id=DOMAIN + ":nonnegative:one-analytic",
    ).activate_fields(report, expected_evaluation=report["evaluation_id"])
    signature = problem()
    budget = learning.SolveBudget(1)
    reference = signature.bind(
        exact, signature=signature, revision="separable-heat-analytic-v1"
    )
    decisions = []
    checks = {}
    audit = {}
    expected = []
    for width in LIVE:
        q = inputs([width])
        request = signature.request_id(q)
        expected.append(request)
        d = channel.route(
            q,
            model=model,
            domain=domain,
            check=positive,
            budget=budget,
            reference=reference,
            reference_check=positive,
        )
        decisions.append(d)
        row = {"status": d.status, "width_m": float(width)}
        if d.prediction is not None:
            field = d.prediction.outputs[FIELD]
            row["rise_K"] = field[0, 0].tolist()
            if d.status == "direct":
                truth = exact(q)[FIELD]
                error = float(np.linalg.norm(field - truth) / np.linalg.norm(truth))
                row["direct_relative_l2"] = error
                checks[request] = error <= LIMIT
        audit[request] = row
    result.metadata["service"] = audit
    channel.record_fields(
        result,
        decisions,
        expected_requests=expected,
        evaluation=report,
        budget=budget,
        direct_checks=checks,
    )
    return [d.status for d in decisions]


def run(root, directory, seal):
    models, pins = candidates(root, seal)
    directory.mkdir(parents=True, exist_ok=False)
    report = review(models)
    result = results.SimulationResult(
        "heat-field-review",
        metadata={
            "training_seal": seal,
            "fit_partitions": pins,
            "live_review": report,
            "domain_revision": DOMAIN,
        },
    )
    winner = (report["selection"] or {}).get("selected")
    routes = []
    if report["accepted"]:
        routes = serve(directory, result, models[winner], report)
    submissions = {}
    if report["status"] in ("passed", "test_failed"):
        # No test labels in either submission, and no test-time reselection.
        planned = groups()
        request = inputs(planned["validation"] + planned["calibration"] + planned["test"])
        for name, model in models.items():
            dataset = model.submit(request)
            dataset.write(directory / name)
            submissions[name] = dataset.fingerprint
        result.metadata["submitted_answers"] = submissions
    manifest = result.write_manifest(directory / "result.json")
    receipt = provenance.verify_manifest(manifest)
    if not receipt.verified:
        raise RuntimeError(receipt.issues)
    return {
        "status": report["status"],
        "winner": winner,
        "routes": routes,
        "seal": receipt.seal_id,
        "submissions": submissions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="case.py default heat archive")
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--seal", required=True, help="Expected training seal, from a trusted source"
    )
    args = parser.parse_args()
    summary = run(args.root, args.directory, args.seal)
    print(json.dumps(summary, allow_nan=False))
    if summary["status"] != "passed":
        raise SystemExit(1)
