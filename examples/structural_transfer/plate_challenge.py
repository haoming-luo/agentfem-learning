"""Freeze a symmetry-aware challenger before obtaining radius-stratified FE labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from plate_campaign import design
from plate_compare import geometry_ids, grid_predictor, partition, plate_regions
from plate_correction import predictors


def reflect_average(request, prediction):
    """Exact horizontal symmetry of this traction problem, not left/right symmetry."""
    _, points = request
    partner = np.arange(192).reshape(-1, 24)[:, -np.arange(24)].ravel()
    np.testing.assert_allclose(points[:, partner, 0], points[..., 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(points[:, partner, 1], 1 - points[..., 1], atol=1e-12, rtol=0)
    parity = {"vm": np.ones((1, 1)), "u": np.array([[1], [-1]])}
    return {
        name: (array + parity[name] * array[..., partner]) / 2
        for name, array in prediction.items()
    }


def freeze(root):
    candidates, ids, validation, sources, _ = predictors(root)
    baseline = candidates["corrected"]
    _, training = partition(root, "training")
    _, anchors = partition(root, "paired")
    cubic = grid_predictor(training, "cubic")
    linear = candidates["coarse"]
    at_anchors = linear(anchors[1])
    residual = {k: v - at_anchors[k] for k, v in anchors[2].items()}
    shifts = {m: grid_predictor((*anchors[:2], residual), m) for m in ("linear", "cubic")}

    def compose(base, shift):
        def predict(request):
            values, correction = base(request), shift(request)
            return reflect_average(request, {k: v + correction[k] for k, v in values.items()})

        return predict

    models = {
        "incumbent": baseline,
        "symmetric": lambda q: reflect_average(q, baseline(q)),
        "cubic_linear": compose(cubic, shifts["linear"]),
        "cubic_cubic": compose(cubic, shifts["cubic"]),
    }
    decision = json.loads((root / "regional.json").read_bytes())
    if (
        not decision["accepted"]
        or decision["selected"] != "corrected"
        or not all(decision["sources"][key] == value for key, value in sources.items())
    ):
        raise ValueError("Unexpected previous decision.")
    prior = (
        "training",
        "validation",
        "test",
        "confirmation",
        "regional",
        "calibration",
        "prospective",
    )
    old = {key for name in prior for key in geometry_ids(design(name))}
    planned = geometry_ids(design("challenge"))
    if old.intersection(planned) or len(set(planned)) != len(planned):
        raise ValueError("Challenge geometry was seen before.")
    gates = {"limits": decision["limits"], "region_limits": decision["region_limits"]}

    def score(model, split):
        return learning.select_field_model(
            {"candidate": model},
            training_ids=ids,
            validation=validation,
            held_out=split,
            objective=("vm", "worst_l2"),
            regions=plate_regions,
            **gates,
        )

    plan = learning.select_field_model(
        models,
        training_ids=ids,
        validation=validation,
        held_out=planned,
        validation_only=True,
        objective=("vm", "worst_l2"),
        objective_regions=("left_inner", "right_inner"),
        regions=plate_regions,
        **gates,
    )

    def rank(entry):
        return max(
            entry["regions"][name]["vm"]["worst_l2"] for name in ("left_inner", "right_inner")
        )

    scores = plan["validation"]
    winner = plan["selected"]
    if winner is None or not scores["incumbent"]["passed"]:
        raise ValueError("No eligible model or previous incumbent failed on validation.")
    policy = {
        "datasets": sources,
        "validation": scores,
        "winner": winner,
        "geometries": planned,
        "sources": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                "plate_challenge.py",
                "plate_campaign.py",
                "plate_compare.py",
                "plate_correction.py",
                "case.py",
            )
        },
        "objective": "minimize worst inner-ring relative L2 across both holes on validation",
        "success": "meet all original limits and improve worst inner-ring error in small and full sets",
        **gates,
    }
    return policy, models, score, rank


def main(root, confirm):
    path = root / "challenge-policy.json"
    policy, models, score, rank = freeze(root)
    winner = policy["winner"]
    if not confirm:
        if (root / "challenge").exists():
            raise ValueError("Freeze before running challenge simulations.")
        with path.open("x") as stream:
            json.dump(policy, stream, indent=2, allow_nan=False)
        print(winner)
        return True
    if json.loads(path.read_bytes()) != policy:
        raise ValueError("Source, data or selection changed after freeze.")
    digest, (ids, request, truth) = partition(root, "challenge")
    if ids != policy["geometries"]:
        raise ValueError("Different challenge geometries.")
    radius = request[0][:, 0]
    result = {}
    for label, mask in {
        "all": radius > 0,
        "small": radius < 0.2,
        "middle": (radius >= 0.2) & (radius < 0.3),
        "large": radius >= 0.3,
    }.items():
        subset = (
            np.asarray(ids)[mask].tolist(),
            tuple(v[mask] for v in request),
            {k: v[mask] for k, v in truth.items()},
        )
        result[label] = {}
        for name in dict.fromkeys(("incumbent", winner)):
            report = score(models[name], subset)
            entry = report["held_out"]
            result[label][name] = {"worst_inner": rank(entry), "test": entry}
            print(label, name, rank(entry))
    success = (
        all(
            result[k][winner]["worst_inner"] < result[k]["incumbent"]["worst_inner"]
            for k in ("small", "all")
        )
        and result["all"][winner]["test"]["passed"]
    )
    with (root / "challenge-report.json").open("x") as stream:
        json.dump(
            {
                "dataset": digest,
                "policy_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "improved": success,
                "winner": winner,
                "scores": result,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if main(args.root, args.confirm) else 1)
