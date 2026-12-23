"""Freeze and route two user-defined field predictors with NumPy alone.

A linearly tapered axial bar has A(x)=A0*(1+b*x/L). With a tensile end
force F and constant E, N=F and u'=F/(E*A). All fields use SI units.
This uses an analytic reference, not an AgentFEM solve or a trained GINO.
"""

import json
from importlib.machinery import PathFinder
from importlib.util import find_spec
from inspect import signature

import numpy as np

LENGTH = 1.0
AREA = 1.0e-4
FORCE = 1000.0
YOUNG = 200e9
X = np.linspace(0, LENGTH, 65)


def exact(taper):
    b = taper[:, None]
    return {"u": FORCE * LENGTH / (YOUNG * AREA) * np.log1p(b * X / LENGTH) / b}


def ids(taper):
    return tuple(f"taper:{x:.4f}" for x in taper)


def run():
    # Detect legacy packages before importing their MPI-dependent learning layer.
    package = find_spec("agentfem.learning") if find_spec("agentfem") else None
    missing = "feature_missing: install the paired AgentFEM core with field selection"
    if not (
        package
        and package.submodule_search_locations
        and PathFinder.find_spec(
            "agentfem.learning.selection", package.submodule_search_locations
        )
    ):
        raise SystemExit(missing)
    from agentfem import learning

    if not (
        hasattr(learning, "select_field_model")
        and hasattr(learning, "predict_fields")
        and "fallback_check" in signature(learning.predict_fields).parameters
    ):
        raise SystemExit(missing)
    train = np.array([0.1, 0.3, 0.5])
    fields = exact(train)["u"]

    def interpolate(values):
        right = np.clip(np.searchsorted(train, values), 1, len(train) - 1)
        left = right - 1
        fraction = ((values - train[left]) / (train[right] - train[left]))[:, None]
        return {"u": fields[left] + fraction * (fields[right] - fields[left])}

    def nearest(values):
        indices = abs(values[:, None] - train).argmin(axis=1)
        return {"u": fields[indices]}

    valid = np.array([0.2, 0.4])
    test = np.array([0.16, 0.36])
    options = {
        "candidates": {"linear": interpolate, "nearest": nearest},
        "candidate_ids": {
            "linear": "axial-taper-v1-linear",
            "nearest": "axial-taper-v1-nearest",
        },
        "training_ids": ids(train),
        "validation": (ids(valid), valid, exact(valid)),
        "held_out": ids(test),
        "limits": {"u": {"worst_l2": 0.01}},
        "objective": ("u", "worst_l2"),
    }
    plan = learning.select_field_model(**options, validation_only=True)
    final = learning.select_field_model(
        **options,
        expected_selection=plan["selection_id"],
        load_held_out=lambda planned: (ids(test), test, exact(test)),
    )
    if not final["accepted"]:
        raise ValueError("No predictor accepted. Do not deploy.")
    winner = final["selected"]

    def check(taper, outputs):
        # Independent integrated equilibrium check at the tip.
        area = AREA * (1 + taper[:, None] * X / LENGTH)
        strain = FORCE / (YOUNG * area)
        tip = np.sum((strain[:, 1:] + strain[:, :-1]) * np.diff(X) / 2, axis=1)
        return np.allclose(outputs["u"][:, -1], tip, rtol=0.01, atol=0)

    def route(b):
        response = learning.predict_fields(
            np.array([b]),
            predict=options["candidates"][winner],
            source=winner,
            domain=lambda t: np.all((train.min() <= t) & (t <= train.max())),
            output_shapes={"u": (1, len(X))},
            check=check,
            fallback=exact,
            fallback_check=check,
        )
        return {
            "taper": b,
            "source": response.source,
            "tip_um": float(response.outputs["u"][0, -1] * 1e6),
        }

    return {"selection": final, "queries": [route(0.24), route(0.65)]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
