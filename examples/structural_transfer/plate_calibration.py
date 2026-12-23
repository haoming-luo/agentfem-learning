"""Check the frozen regional winner on two independent uniform geometry streams."""

import argparse
import hashlib
import json
from pathlib import Path

from agentfem import learning
from plate_campaign import design
from plate_compare import geometry_ids, partition, plate_regions
from plate_correction import predictors


def audit(root):
    raw = (root / "regional.json").read_bytes()
    decision = json.loads(raw)
    if decision["accepted"] is not True:
        raise ValueError("No accepted regional winner to calibrate.")
    models, _, _, sources, _ = predictors(root)
    if not all(decision["sources"][k] == v for k, v in sources.items()):
        raise ValueError("Different training or validation data.")
    prior = ("training", "validation", "test", "confirmation", "regional")
    development = [key for name in prior for key in geometry_ids(design(name))]
    fingerprints = {}
    fingerprints["calibration"], split = partition(root, "calibration")

    def load(ids):
        fingerprints["prospective"], test = partition(root, "prospective")
        return test

    selected = decision["selected"]
    digest = hashlib.sha256(raw).hexdigest()
    report = learning.calibrate_field_errors(
        models[selected], model_id=f"{selected}:{digest}",
        development_ids=development, calibration=split,
        limits=decision["limits"], regions=plate_regions,
        region_limits=decision["region_limits"], coverage=0.90,
        held_out=geometry_ids(design("prospective")), load_held_out=load,
    )
    report["datasets"] = fingerprints
    report["assumption"] = (
        "Independent uniform radius and spacing in the training rectangle; fixed 1 MPa; "
        "192 registered probes; excludes search-selected designs."
    )
    report["source_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("case.py", "plate_campaign.py", "plate_compare.py", "plate_correction.py")
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with (args.root / "coverage.json").open("x") as stream:
        stream.write(encoded + "\n")
    print(result["bound"], result["held_out"]["observed_coverage"])
    passed = (
        result["within_limits"]
        and not result["held_out"]["outside_limits"]
        and result["held_out"]["observed_coverage"] >= result["coverage"]
    )
    raise SystemExit(0 if passed else 1)
