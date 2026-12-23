"""Post hoc reference sensitivity on the smallest-radius quarter; never refit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from case import solve
from plate_compare import partition, plate_regions
from plate_correction import predictors


def audit(root):
    raw = (root / "coverage.json").read_bytes()
    report = json.loads(raw)
    frozen = (root / "regional.json").read_bytes()
    selection = json.loads(frozen)
    key = selection["selected"]
    if report["model_id"] != f"{key}:{hashlib.sha256(frozen).hexdigest()}":
        raise ValueError("Original model selection changed.")
    models, _, _, sources, _ = predictors(root)
    if not all(selection["sources"][name] == value for name, value in sources.items()):
        raise ValueError("Unexpected model inputs.")
    data_id, (ids, request, original) = partition(root, "prospective")
    if report["datasets"]["prospective"] != data_id:
        raise ValueError("Prospective labels changed.")
    points = request[1]
    predicted = models[key](request)
    observations = {}
    for i, (r, d) in enumerate(request[0]):
        if r >= 0.20:
            continue
        coords, disp, stress = solve("plate", r, 1e6, h=0.00875, spacing=d)
        np.testing.assert_allclose(points[i], coords, rtol=0, atol=1e-12)
        fine = {"vm": stress[None, None, :], "u": disp.T[None, ...]}
        masks = plate_regions(tuple(v[i:i+1] for v in request))
        observations[ids[i]] = {
            "outside_bound": ids[i] in report["held_out"]["outside_bound"],
            "refined_reference": {k: v.tolist() for k, v in fine.items()},
            "scores_against_refined": {
                name: {
                    k: learning.sampled_field_errors(v, candidate[k][i:i+1], regions=masks)
                    for k, v in fine.items()
                }
                for name, candidate in (("previous_fem", original), ("model", predicted))
            },
        }
        print(ids[i], flush=True)
    if not observations:
        raise ValueError("No small-radius geometries available.")
    return {
        "scope": "post hoc small-radius sensitivity; not calibration or an additional holdout",
        "coverage_sha256": hashlib.sha256(raw).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).with_name("case.py").read_bytes()).hexdigest(),
        "reference_h": 0.0175,
        "refined_h": 0.00875,
        "samples": observations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    path = args.root / "small_radius.json"
    if path.exists():
        raise FileExistsError(path)
    encoded = json.dumps(audit(args.root), indent=2, allow_nan=False)
    with path.open("x") as stream:
        stream.write(encoded + "\n")
