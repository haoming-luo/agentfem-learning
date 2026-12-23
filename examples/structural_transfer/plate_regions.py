"""Localize validation failures without re-ranking on held-out geometries."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import datasets, learning, provenance
from plate_compare import grid_predictor, partition, plate_regions


def audit(root):
    training_id, training = partition(root, "training")
    validation = datasets.ScientificFieldDataset.read(root / "validation" / "fields")
    points = validation.coordinates["probes"]
    size = validation.parameters["radius"]
    spacing = validation.parameters["spacing"]
    params = np.column_stack((size, spacing))
    fields = {key: validation.fields[key] for key in ("vm", "u")}
    estimates = {
        key: grid_predictor(training, key)((params, points)) for key in ("linear", "cubic")
    }
    for label in ("gino-2026", "gino-2027"):
        result = root / label / "result.json"
        if not provenance.verify_manifest(result).verified:
            raise ValueError("Failed artifact integrity verification.")
        if json.loads(result.read_bytes())["metadata"]["dataset"]["fingerprint"] != training_id:
            raise ValueError("Different training source.")
        with np.load(result.parent / "held_out_fields.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["case_ids"], validation.case_ids)
            np.testing.assert_array_equal(data["output_queries"], points)
            estimates[label] = {}
            for i, name in enumerate(fields):
                np.testing.assert_allclose(
                    data[f"reference_{i}"], fields[name], rtol=1e-6, atol=0
                )
                estimates[label][name] = data[f"prediction_{i}"]
    regions = plate_regions((params, points))
    return {
        "validation": validation.fingerprint,
        "scope": "diagnostic only; registered probes not boundary traces",
        "models": {
            key: {
                k: learning.sampled_field_errors(ref, pred[k], regions=regions)
                for k, ref in fields.items()
            }
            for key, pred in estimates.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    report = audit(args.root)
    with (args.root / "regions.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    for key, scores in report["models"].items():
        print(key, [(k, v["worst_l2"], v["worst_linf"]) for k, v in scores["vm"].items()])
