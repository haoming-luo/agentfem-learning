"""Estimate amortization after accuracy selection; never rescore held-out labels."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def estimate(report, reference_seconds):
    """Compare identical-size batches; include only the chosen model's fit."""
    if not report["accepted"]:
        return {"status": "no_accepted_model"}
    winner = report["selected"]
    timing = report["benchmark_cost"][winner]
    if timing["fit_seconds"] is None:
        return {"status": "unknown_training_cost"}
    batch = len(report["partitions"]["validation"])
    if batch == 0 or len(reference_seconds) != batch:
        raise ValueError("Expected one reference duration per validation case.")
    fit = timing["fit_seconds"]
    data = report["training_fem_seconds"]
    warm = timing["validation_batch_seconds"]
    if not all(math.isfinite(t) and t >= 0 for t in [fit, data, warm, *reference_seconds]):
        raise ValueError("Invalid timings.")
    if min(reference_seconds) == 0 or warm == 0:
        raise ValueError("Insufficient timing resolution.")
    fem = math.fsum(reference_seconds)
    saving = fem - warm
    offline = data + fit + fem
    return {
        "status": "estimated" if saving > 0 else "no_saving",
        "model": winner,
        "batch_size": batch,
        "validation_fem_seconds": fem,
        "warm_predict_seconds": warm,
        "offline_seconds": offline,
        "break_even_batches": math.ceil(offline / saving) if saving > 0 else None,
    }


def analyze(root, row):
    family = row["family"]
    folder = "refined_mesh" if family == "bracket" else "fine"
    with np.load(root / folder / f"{family}.npz") as data:
        _, idx = np.unique(data["size_m"], return_inverse=True)
        mask = idx % 4 == 1
        if [f"{s:.10f}" for s in data["size_m"][mask]] != row["partitions"]["validation"]:
            raise ValueError("Validation geometries differ from ranking.")
        return estimate(row, data["seconds"][mask])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.ranking.read_bytes())
    result = {row["family"]: analyze(args.ranking.parent, row) for row in rows}
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(encoded + "\n")
    print(encoded)
