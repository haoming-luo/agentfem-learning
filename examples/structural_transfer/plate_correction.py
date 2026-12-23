"""Nested coarse/fine predictions on two independent continuous plate parameters."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import datasets, learning
from plate_campaign import design
from plate_compare import geometry_ids, grid_predictor, partition, plate_regions

from agentfem_learning.neural_operators import paired_field_differences


def predictors(root):
    read = datasets.ScientificFieldDataset.read
    coarse = read(root / "training" / "fields")
    fine = read(root / "paired" / "fields")
    delta = paired_field_differences(
        coarse, fine,
        assumption="same plate, elastic law, material probes and 1 MPa traction; h halved",
    )
    ids, training = partition(root, "training")
    anchor_id, anchors = partition(root, "paired")
    validation_id, validation = partition(root, "validation")
    if ids != coarse.fingerprint or anchor_id != fine.fingerprint:
        raise ValueError("Training dataset changed during pairing.")
    params = anchors[1][0]
    aligned = np.lexsort((delta.parameters["spacing"], delta.parameters["radius"]))
    correction = (
        anchors[0], anchors[1],
        {k: delta.fields["delta_" + k][aligned] for k in ("u", "vm")},
    )
    np.testing.assert_array_equal(params, design("paired"))
    coarse_model = grid_predictor(training, "linear")
    residual_model = grid_predictor(correction, "linear")

    def corrected(request):
        base, shift = coarse_model(request), residual_model(request)
        return {key: base[key] + shift[key] for key in base}

    sources = {
        "coarse": ids, "anchors": anchor_id,
        "difference": delta.fingerprint, "validation": validation_id,
    }

    candidates = {
        "coarse": coarse_model,
        "fine_only": grid_predictor(anchors, "linear"),
        "corrected": corrected,
    }
    cost = {
        "coarse": coarse.case_count,
        "fine_only": fine.case_count,
        "corrected": coarse.case_count + fine.case_count,
    }
    return candidates, training[0], validation, sources, cost


def experiment(root, *, regional=False):
    candidates, ids, validation, sources, cost = predictors(root)
    split = "regional" if regional else "confirmation"

    def confirm(planned):
        sources[split], confirmation = partition(root, split)
        return confirmation

    report = learning.select_field_model(
        candidates,
        training_ids=ids,
        validation=validation,
        held_out=geometry_ids(design(split)),
        load_held_out=confirm,
        limits={"vm": {"worst_l2": 0.10}, "u": {"worst_l2": 0.05}},
        objective=("vm", "worst_l2"),
        regions=plate_regions if regional else None,
        region_limits={
            key: {"vm": {"worst_l2": 0.05, "worst_linf": 0.08}}
            for key in ("left_inner", "right_inner", "outer")
        } if regional else None,
    )
    report.update(
        sources=sources,
        training_cost=cost,
        method="registered bilinear interpolation, with or without additive field difference",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--regional", action="store_true")
    args = parser.parse_args()
    target = args.root / ("regional.json" if args.regional else "correction.json")
    if target.exists():
        raise FileExistsError(target)
    result = experiment(args.root, regional=args.regional)
    with target.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result["selected"], result["accepted"])
    raise SystemExit(0 if result["accepted"] else 1)
