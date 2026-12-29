# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Preview an aggregate field review on the reviewer's machine. No uploads."""

import argparse
import json
import sys


def _problem(code):
    print(json.dumps({"schema": "agentfem.review-error.v1", "code": code}), file=sys.stderr)
    return 2


class _Arguments(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes unexpected user arguments to stderr.
        raise SystemExit(_problem("invalid_arguments"))


def _cohort(record, learning, run):
    checked = learning.field_run_summary(record, expected_run=run)
    # Only approved aggregates: no release IDs, requests, model names or timings.
    result = {
        k: checked[k]
        for k in (
            "planned",
            "counts",
            "missing",
            "unresolved",
            "reference_calls",
            "call_limit",
            "direct_checks",
            "evaluation",
        )
    }
    checks = result["direct_checks"]
    complete = (
        result["unresolved"] == 0
        and result["missing"] == 0
        and checks["resolved"] == result["counts"]["direct"]
        and checks["misses"] == 0
    )
    return {
        "schema": "agentfem-learning.cohort-preview.v1",
        "status": "complete" if complete else "needs_review",
        **result,
    }


def main(argv=None):
    parser = _Arguments(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", help="reviewer-owned local result.json")
    parser.add_argument("--seal", required=True, help="independently recorded result seal")
    pins = parser.add_mutually_exclusive_group(required=True)
    pins.add_argument("--evaluation", help="independently recorded evaluation ID")
    pins.add_argument("--run", help="independently recorded field run ID")
    parser.add_argument(
        "--entry", help="metadata key (defaults to field_evaluation or field_run)"
    )
    args = parser.parse_args(argv)
    try:
        # Inspect the lightweight provenance module first. Older cores may
        # initialize MPI on import of agentfem.learning.
        from agentfem import provenance

        if not hasattr(provenance, "read_verified_manifest"):
            return _problem("feature_missing")
        from agentfem import learning

        if not hasattr(learning, "field_review_summary"):
            return _problem("feature_missing")
        if args.run is not None and not hasattr(learning, "field_run_summary"):
            return _problem("feature_missing")
    except ImportError:
        return _problem("dependency_missing")

    try:
        record = provenance.read_verified_manifest(args.manifest, expected_seal=args.seal)
        if (
            record.get("schema") != "agentfem.simulation-result"
            or record.get("status") != "completed"
        ):
            return _problem("incomplete_result")
    except Exception:  # noqa: BLE001 - redact all errors at the disclosure boundary
        # Raw exceptions can contain file paths and project labels. Keep
        # detailed inspection in the reviewer's local Python workflow.
        return _problem("unverified_result")
    try:
        if args.run is not None:
            cohort = record["metadata"][args.entry or "field_run"]
            summary = _cohort(cohort, learning, args.run)
        else:
            review = record["metadata"][args.entry or "field_evaluation"]
            summary = learning.field_review_summary(review, expected_evaluation=args.evaluation)
    except ImportError:
        return _problem("dependency_missing")
    except Exception:  # noqa: BLE001 - do not print names from rejected evidence
        return _problem("unconfirmed_review")
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0 if summary["status"] in {"passed", "complete"} else 3


if __name__ == "__main__":
    raise SystemExit(main())
