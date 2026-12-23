"""Correct coarse bracket predictions with six fine anchors, then seal a new test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem import learning, provenance
from bracket_recheck import _reference
from rank import fit, read
from scipy.interpolate import PchipInterpolator


def ids(sizes):
    return [f"{s:.10f}" for s in sizes]


def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    prior = root / "frozen-ranking"
    audit = json.loads((prior / "bracket-sensitivity.json").read_bytes())
    valid, _, _ = read(prior / "references/bracket.npz", "blind")
    np.testing.assert_array_equal(valid[0], [v["size_m"] for v in audit["cases"]])
    np.testing.assert_array_equal(valid[1], 1.5)
    np.testing.assert_array_equal(audit["mesh_m"][-1], 0.005)
    reference = np.array([v["refined_fields_MPa"][-1] for v in audit["cases"]])
    training = root / "fine/bracket.npz"
    train, y, _ = read(training, "training")
    anchors = np.unique(train[0])[::2]
    np.testing.assert_allclose(anchors, np.linspace(0.15, 0.35, 6))
    key, data = _reference(output / "anchors", anchors, 0.005)
    q = anchors, np.ones(len(anchors)), data["probes"]
    fine = data["vm"][:, 0] / 1e6
    recipe = {
        "sources": {
            p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
            for p in ("case.py", "rank.py", "bracket_recheck.py", Path(__file__).name)
        },
        "coarse": hashlib.sha256(training.read_bytes()).hexdigest(),
        "anchor_campaign": key,
        "anchors": anchors.tolist(),
        "fine_MPa": hashlib.sha256(fine.tobytes()).hexdigest(),
        "seed": 2026,
    }

    def corrected(base):
        curve = PchipInterpolator(anchors, fine - base(q), axis=0, extrapolate=False)
        return lambda req: base(req) + curve(req[0]) * req[1][:, None]

    models = {"fine_only": corrected(lambda req: 0.0)}
    for name in ("mlp", "pod_pchip"):
        base = fit(name, train, y, recipe["seed"])
        models[name] = base
        models[name + "_corrected"] = corrected(base)
    rng = np.random.default_rng(6121803)
    sizes = 0.15 + (0.2 / 12) * (np.arange(12) + rng.uniform(0.1, 0.9, 12))
    options = {
        "candidates": {
            name: (lambda req, fn=fn: {"vm": fn(req)}) for name, fn in models.items()
        },
        "candidate_ids": {
            name: provenance.content_fingerprint(dict(recipe, model=name)) for name in models
        },
        "training_ids": ids(train[0]),
        "validation": (ids(valid[0]), valid, {"vm": reference}),
        "held_out": ids(sizes),
        "limits": {"vm": {"worst_l2": 0.10, "worst_linf": 0.08}},
        "regions": lambda r: {
            "corner": np.linalg.norm(r[2] - r[0][:, None, None], axis=2) < 0.1
        },
        "region_limits": {"corner": {"vm": {"worst_l2": 0.05, "worst_linf": 0.08}}},
        "objective": ("vm", "worst_linf"),
        "objective_regions": ("corner",),
    }
    plan = learning.select_field_model(**options, validation_only=True)
    with (output / "plan.json").open("x") as stream:
        json.dump(
            {"plan": plan, "recipe": recipe, "sizes": sizes.tolist(), "mesh_limit": 0.01},
            stream,
            indent=2,
            allow_nan=False,
        )
    print("Selected:", plan["selected"], flush=True)
    verification = {}

    def confirm(expected):
        campaigns = {}
        for h in (0.00875, 0.005):
            fp, fields = _reference(output / "confirmation", sizes, h)
            campaigns[str(h)] = fp
            if h == 0.00875:
                coarse = fields
        np.testing.assert_array_equal(fields["probes"], coarse["probes"])
        verification["campaigns"] = campaigns
        verification["mesh"] = learning.sampled_field_errors(
            fields["vm"][:, 0], coarse["vm"][:, 0]
        )["all"]
        req = sizes, np.ones(len(sizes)), fields["probes"]
        return ids(sizes), req, {"vm": fields["vm"][:, 0] / 1e6}

    report = learning.select_field_model(
        **options, expected_selection=plan["selection_id"], load_held_out=confirm
    )
    accepted = report["accepted"] and verification["mesh"]["worst_l2"] <= 0.01
    with (output / "report.json").open("x") as stream:
        json.dump(
            {"report": report, "verification": verification, "accepted": accepted},
            stream,
            indent=2,
            allow_nan=False,
        )
    print(accepted, report["held_out"], verification)
    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.root, args.output) else 1)
