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


def main(argv=None):
    parser = _Arguments(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", help="reviewer-owned local result.json")
    parser.add_argument("--seal", required=True, help="independently recorded result seal")
    parser.add_argument(
        "--evaluation", required=True, help="independently recorded evaluation ID"
    )
    parser.add_argument(
        "--entry", default="field_evaluation", help="evaluation key under metadata"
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
        review = record["metadata"][args.entry]
        summary = learning.field_review_summary(review, expected_evaluation=args.evaluation)
    except ImportError:
        return _problem("dependency_missing")
    except Exception:  # noqa: BLE001 - do not print names from rejected evidence
        return _problem("unconfirmed_review")
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0 if summary["status"] == "passed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
