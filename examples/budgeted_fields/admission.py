"""Post-hoc physical admissibility of the frozen study. Do not rescore."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import datasets, learning
from coupon import field
from fidelity import SEEDS, fields
from fidelity_trial import run
from review import read, take


def problem():
    return learning.FieldSignature(
        layout="clamped-coupon:192-oriented-probes:1MPa:v1",
        inputs=(
            learning.FieldEncoding("left", "input", "m", shape=()),
            learning.FieldEncoding("right", "input", "m", shape=()),
            learning.FieldEncoding("spacing", "input", "m", shape=()),
            learning.FieldEncoding("aspect", "input", "1", shape=()),
        ),
        outputs=(field("vm", "output", "Pa"), field("u", "output", "m", 2)),
        output_bounds={"vm": (0.0, None)},
    )


def violations(spec, values, scores):
    """Separate physical rejection from the original numerical failure."""
    n = len(scores)
    if set(values) != {"vm", "u"} or any(len(v) != n for v in values.values()):
        raise ValueError("Expected every scored output.")
    rows = []
    for index, case in enumerate(scores):
        part = take(values, slice(index, index + 1))
        try:
            spec.validate_outputs(part, count=1)
        except learning.FieldBoundsError as exc:
            rows.append(
                {
                    "index": index,
                    "field": exc.field,
                    "side": exc.side,
                    "vm_min_pa": float(part["vm"].min()),
                    "passed_original": case["ratio"] <= 1,
                }
            )
    return {
        "count": n,
        "violations": rows,
        "rejected": len(rows),
        "rejected_despite_accuracy": sum(r["passed_original"] for r in rows),
    }


def audit(root, pin):
    spec = problem()
    run(root, "replay", pin)
    groups = read(root / "review.json")["groups"]
    # A projected invariant need not preserve the mathematical sign. Check
    # the actual samples of the reference and training fields as well.
    sources = ["requests", "test", "check"] + [
        f"{seed}/{part}" for seed in SEEDS for part in ("fine", "coarse")
    ]
    minima = {}
    for name in sources:
        dataset = datasets.ScientificFieldDataset.read(root / name / "fields")
        data = spec.validate_outputs(fields(dataset), count=dataset.case_count)
        minima[name] = float(data["vm"].min())
    report = {}
    for seed in SEEDS:
        by_arm = {}
        for arm in ("fine", "online", "offline"):
            with np.load(root / str(seed) / (arm + ".npz"), allow_pickle=False) as saved:
                data = dict(saved)
            by_arm[arm] = {}
            for start, group in ((0, "circle"), (20, "ellipse")):
                scores = groups[group]["arms"][str(seed)][arm]["cases"]
                by_arm[arm][group] = violations(
                    spec, take(data, slice(start, start + 20)), scores
                )
        report[str(seed)] = by_arm
    return {
        "post_hoc": True,
        "review": pin,
        "signature": spec.summary(),
        "signature_id": spec.fingerprint,
        "source_vm_min_pa": minima,
        "seeds": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit(args.root, args.pin)
    text = json.dumps(report, sort_keys=True, allow_nan=False, indent=2)
    if args.out is None:
        print(text)
    else:
        with args.out.open("x") as stream:
            stream.write(text + "\n")
