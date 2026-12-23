# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Review three historical decisions without the companion, weights or live database."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning, provenance


def replay(path, *, head, seal):
    path = Path(path)
    receipt = provenance.verify_manifest(path)
    if not receipt.verified or receipt.seal_id != seal:
        raise ValueError("Unexpected release demonstration or broken seal.")
    record = json.loads(path.read_bytes())
    if record["provenance_seal"]["seal_id"] != seal:
        raise ValueError("The selected record changed.")
    data = record["metadata"]
    if record["name"] != "rod-release-drill" or record["status"] != "completed":
        raise ValueError("Not a completed rod release drill.")
    latest = learning.ModelReleases.replay(data["releases"], expected_head=head)
    if [e["action"] for e in latest["events"][1:]] != [
        "activate",
        "activate",
        "withdraw",
        "activate",
    ]:
        raise ValueError("Unexpected release sequence.")
    request = {"a": np.array([data["request"]["a"]])}
    a = request["a"][0]
    if not 0.02 <= a <= 0.42:
        raise ValueError("Request outside protocol.")
    # Independent arithmetic: integrate 1/k on each probe interval with
    # an eight-point Gauss rule, not the producer's logarithm.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    x = (np.arange(64)[:, None] + 0.5 * (1 + nodes)) / 64
    target = np.r_[0.0, np.cumsum(10 / (1 + a * x) @ weights / 128)]
    rows = []
    for item, index in zip(data["answers"], (1, 2, 4), strict=True):
        row = item["decision"]
        event = latest["events"][index]
        review = data["reviews"][event["evidence_id"]]
        evaluation = review["evaluation"]
        earlier = learning.ModelReleases.replay(
            latest,
            expected_head=head,
            decision=row,
            evaluation=evaluation,
        )
        signature = learning.FieldSignature.from_summary(evaluation["signature"])
        revision = provenance.content_fingerprint(review["recipe"])
        if (
            earlier["head"] != provenance.content_fingerprint(event)
            or row["status"] != "direct"
            or row["request_id"] != signature.request_id(request)
            or row["model_id"]
            != provenance.content_fingerprint(
                {"signature": signature.fingerprint, "revision": revision}
            )
        ):
            raise ValueError("Mismatched model, query or review.")
        field = np.asarray(item["rise_K"], dtype=float)
        errors = learning.sampled_field_errors(target[None, :], field[None, :])["all"]
        if (
            field.shape != (65,)
            or abs(field[0]) > 1e-12
            or np.any(np.diff(field) <= 0)
            or max(errors["worst_l2"], errors["peak_relative"]) > 0.002
        ):
            raise ValueError("Historical answer failed the independent rod test.")
        rows.append(
            {
                "model_id": row["model_id"],
                "head": earlier["head"],
                "now_withdrawn": row["model_id"] in latest["withdrawn"],
                "end_K": float(field[-1]),
                "relative_l2": errors["worst_l2"],
            }
        )
    if [r["now_withdrawn"] for r in rows] != [False, True, False] or (
        rows[0]["model_id"] != rows[2]["model_id"]
        or data["answers"][0]["rise_K"] != data["answers"][2]["rise_K"]
    ):
        raise ValueError("Expected exact restoration of first model and answer.")
    if json.loads(path.read_bytes()) != record or provenance.verify_manifest(path) != receipt:
        raise ValueError("Evidence changed during review.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--head", required=True)
    parser.add_argument("--seal", required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.path, head=args.head, seal=args.seal)))
