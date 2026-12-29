"""Explicitly approve, recover or inspect the one outstanding rod reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning, provenance
from rod import problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--ledger", help="Existing controller pin for recovery or inspection.")
    parser.add_argument("action", choices=("prepare", "approve", "recover", "inspect"))
    args = parser.parse_args()
    root = args.root.resolve()
    record = provenance.read_verified_manifest(root / "result.json", expected_seal=args.seal)
    metadata = record["metadata"]
    cohort = metadata["field_run"]
    summary = learning.field_run_summary(cohort, expected_run=args.run)
    if summary["counts"]["deferred"] != 1:
        raise ValueError("Expected exactly one deferred decision.")
    (decision,) = [d for d in cohort["decisions"] if d["status"] == "deferred"]
    a = metadata["requests"][cohort["requests"].index(decision["request_id"])]
    if problem().request_id({"a": np.array([a])}) != decision["request_id"]:
        raise ValueError("Changed physical input.")
    release = learning.ModelReleases(root / "project.sqlite", summary["release_head"])
    release.require(summary["model_id"])
    plan = learning.FieldReviews.restore(
        metadata["deferred_review"], root / "reference", arguments=("--a", str(a))
    )
    if any(plan.summary()[k] != decision[k] for k in ("model_id", "policy_id", "request_id")):
        raise ValueError("Review plan does not match the deferred request.")
    db = root / "review.sqlite"
    if args.action == "prepare":
        ledger = learning.FieldReviews.create(db, calls=1)
        print(
            json.dumps(
                {"ledger": ledger.ledger_id, "job": plan.job_id, "remaining": ledger.remaining}
            )
        )
        return
    if not args.ledger:
        parser.error("Use --ledger with the ID from prepare.")
    ledger = learning.FieldReviews(db, calls=1, expected_ledger=args.ledger)
    target = root / "local-worker"
    if args.action in {"approve", "recover"}:
        receipt = ledger.submit(plan, target=target, authorize=args.action == "approve")
        if args.action == "approve":
            print(json.dumps({"run_id": receipt["run_id"], "remaining": ledger.remaining}))
            return
        ledger.fetch(plan, target=target)

    def check(res, folder):
        actual = np.array(res["metadata"]["rise_K"])
        x = np.linspace(0, 1, 65)
        truth = 10 * np.log1p(a * x) / a
        return bool(
            actual.shape == truth.shape and np.allclose(actual, truth, rtol=1e-4, atol=1e-7)
        )

    result = ledger.inspect(plan, check=check, decision=decision, release=release)
    print(json.dumps({**result, "remaining": ledger.remaining}))
    if not result["accepted"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
