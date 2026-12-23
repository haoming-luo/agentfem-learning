"""Check if a frozen small-radius gain survives a finer reference mesh."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from case import solve
from plate_challenge import freeze
from plate_compare import partition, plate_regions


def replay(root):
    raw = (root / "challenge-report.json").read_bytes()
    report = json.loads(raw)
    policy, models, _, _ = freeze(root)
    prior = (root / "challenge-policy.json").read_bytes()
    if (
        policy != json.loads(prior)
        or hashlib.sha256(prior).hexdigest() != report["policy_sha256"]
    ):
        raise ValueError("Challenge policy changed.")
    digest, (ids, request, original) = partition(root, "challenge")
    if digest != report["dataset"] or ids != policy["geometries"]:
        raise ValueError("Challenge geometry or field changed.")
    if policy["winner"] != report["winner"] or policy["winner"] == "incumbent":
        raise ValueError("No matching challenger.")
    fields = {name: models[name](request) for name in ("incumbent", policy["winner"])}
    fields["original_fem"] = original
    samples = {}
    for i, (r, d) in enumerate(request[0]):
        if r >= 0.20:
            continue
        points, u, vm = solve("plate", r, 1e6, h=0.00875, spacing=d)
        np.testing.assert_allclose(request[1][i], points, rtol=0, atol=1e-12)
        refined = {"vm": vm[None, None, :], "u": u.T[None, ...]}
        masks = plate_regions(tuple(v[i : i + 1] for v in request))
        row = {}
        for name, prediction in fields.items():
            scores = {
                k: learning.sampled_field_errors(ref, prediction[k][i : i + 1], regions=masks)
                for k, ref in refined.items()
            }
            row[name] = max(
                scores["vm"][side + "_inner"]["worst_l2"] for side in ("left", "right")
            )
        samples[ids[i]] = {
            "inner_l2": row,
            "reference": {k: v.tolist() for k, v in refined.items()},
        }
        print(ids[i], row, flush=True)
    errors = [entry["inner_l2"] for entry in samples.values()]
    return {
        "scope": "post-hoc sensitivity of small-radius inner stress; no refit",
        "comparison_sha256": hashlib.sha256(raw).hexdigest(),
        "h": 0.00875,
        "winner": policy["winner"],
        "worst": {k: max(v[k] for v in errors) for k in fields},
        "improved_count": sum(v[policy["winner"]] < v["incumbent"] for v in errors),
        "samples": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    path = args.root / "challenge-mesh.json"
    if path.exists():
        raise FileExistsError(path)
    data = replay(args.root)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    print(data["worst"], data["improved_count"])
