# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Score immutable submitted answers, without importing the author's code."""

import argparse
import json
from pathlib import Path

import numpy as np
from problem import GROUPS, LIMITS, PROBLEM, X, challenge, inputs, learning, new_directory


def receive(directory, fingerprint):
    """Accept only the published requests, before reading any reference."""
    if not hasattr(PROBLEM, "read_submission"):
        raise SystemExit("feature_missing: use the paired field exchange build")
    return PROBLEM.read_submission(
        directory, requests=challenge(), expected_fingerprint=fingerprint, max_bytes=1_048_576
    )


def reference(ids):
    q = inputs(ids)
    a = q["a"][:, None]
    return ids, q, {"rise": 10 * np.log1p(a * X) / a}


def score(directory, fingerprint, expected_plan=None):
    replay = receive(directory, fingerprint)
    return learning.evaluate_fields(
        models={"submission": replay},
        training_ids=GROUPS["training"],
        validation=reference(GROUPS["validation"]),
        calibration_ids=GROUPS["calibration"],
        test_ids=GROUPS["test"],
        partition_inputs={key: inputs(ids) for key, ids in GROUPS.items()},
        limits=LIMITS,
        objective=("rise", "worst_l2"),
        coverage=0.9,
        load_calibration=reference,
        expected_plan=expected_plan,
        load_test=None if expected_plan is None else reference,
    )


def inspect_result(directory, expected):
    from agentfem import provenance

    # Reviewer-owned local run only. Do not accept author-supplied result.json.
    path = Path(directory) / "result.json"
    if not hasattr(provenance, "read_verified_manifest"):
        raise SystemExit("feature_missing: use the paired field exchange build")
    try:
        record = provenance.read_verified_manifest(path, expected_seal=expected)
    except ValueError:
        raise ValueError("Unexpected result seal or changed reviewer record") from None
    review = record.get("metadata", {}).get("field_evaluation")
    if (
        not isinstance(review, dict)
        or review.get("schema") != "agentfem.field-evaluation.v1"
        or not isinstance(review.get("models"), dict)
        or set(review.get("models", {})) != {"submission"}
        or not isinstance(review.get("submissions"), dict)
        or not isinstance(review["submissions"].get("submission"), dict)
        or review.get("submissions", {}).get("submission", {}).get("scope")
        != "submitted_answers_only"
        or provenance.content_fingerprint(review.get("signature")) != PROBLEM.fingerprint
        or review.get("partitions") != {k: list(v) for k, v in GROUPS.items()}
        or review.get("coverage") != 0.9
        or review.get("accepted") is not (review.get("status") == "passed")
    ):
        raise ValueError("Not a reviewer record for this problem")
    status = review.get("status")
    if status in ("passed", "test_failed", "frozen", "no_candidate", "calibration_failed"):
        selection = review.get("selection")
        if not isinstance(selection, dict) or selection.get("limits") != LIMITS:
            raise ValueError("Review limits differ from the question")
    if status in ("passed", "test_failed"):
        learning.field_review_summary(review, expected_evaluation=review.get("evaluation_id"))
    elif review.get("test") is not None or status not in {
        "frozen",
        "no_candidate",
        "calibration_failed",
        "predictor_failed",
        "incompatible",
    }:
        raise ValueError("Unexpected review stage")
    elif status == "frozen":
        content = {k: v for k, v in review.items() if k not in {"plan_id", "status"}}
        if review.get("plan_id") != provenance.content_fingerprint(content):
            raise ValueError("Unexpected frozen plan")
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check", help="Check only the answer files and request IDs")
    check.add_argument("answers")
    check.add_argument("fingerprint")
    for name in ("freeze", "confirm"):
        action = actions.add_parser(name)
        action.add_argument("answers")
        action.add_argument("fingerprint")
        action.add_argument("output")
        if name == "confirm":
            action.add_argument("--plan", required=True)
    inspect = actions.add_parser("inspect")
    inspect.add_argument("directory")
    inspect.add_argument("seal")
    args = parser.parse_args()
    if args.action == "check":
        submitted = receive(args.answers, args.fingerprint)
        print(
            json.dumps(
                {
                    "status": "ready_for_review",
                    "accepted": False,
                    "requests": len(submitted.requests),
                    "scope": "submitted_answers_only",
                }
            )
        )
        return
    if args.action == "inspect":
        report = inspect_result(args.directory, args.seal)
        seal = args.seal
    else:
        from agentfem import provenance
        from agentfem.results import SimulationResult

        if Path(args.output).exists():
            raise FileExistsError("Use a new output directory")
        report = score(args.answers, args.fingerprint, getattr(args, "plan", None))
        directory = new_directory(args.output)
        result = SimulationResult("rod-answers", metadata={"field_evaluation": report})
        path = result.write_manifest(directory / "result.json")
        verification = provenance.verify_manifest(path)
        if not verification.verified:
            raise ValueError("Review record integrity check failed")
        seal = verification.seal_id
    print(
        json.dumps(
            {
                "status": report["status"],
                "accepted": report["accepted"],
                "plan": report.get("plan_id"),
                "evaluation": report.get("evaluation_id"),
                "seal": seal,
                "scope": "submitted_answers_only",
                "coverage": (report.get("test") or {}).get("observed_coverage"),
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    if not report["accepted"] and report["status"] != "frozen":
        raise SystemExit(2)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
