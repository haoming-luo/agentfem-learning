"""Design-only identities, registered probes and a fixed kernel predictor."""

import numpy as np
from agentfem import campaigns
from coupon import SPACE, probes

from agentfem_learning.neural_operators import (
    campaign_acquisition_plan,
    operator_ensemble_disagreement,
)

SEEDS = (1223101, 1223102, 1223103)
ARMS = ("fixed", "coverage", "guided")
FINE = 0.0175
CHECK = 0.011
HOLDOUT_SEED = 1223199


def draws(seed, count=64):
    rng = np.random.Generator(np.random.PCG64(seed))
    triples = rng.uniform([0.15, 0.15, 1], [0.35, 0.35, 1.6], (count, 3))
    return [
        SPACE.validate({"left": l, "right": r, "spacing": s, "aspect": 1.0})
        for l, r, s in triples
    ]


def holdout():
    cases = draws(HOLDOUT_SEED, 40)
    return [*cases[:20], *[{**p, "aspect": 0.72} for p in cases[20:]]]


def check_split():
    rows = [p for seed in SEEDS for p in draws(seed)] + holdout()
    groups = {
        (round(p["left"], 10), round(p["right"], 10), round(p["spacing"], 10)) for p in rows
    }
    if len(groups) != len(rows) or any(l == r for l, r, _ in groups):
        raise ValueError("Duplicate design or overlap with older equal-hole experiments.")
    return rows


def bind(problem, rows):
    return problem.plan(campaigns.explicit(SPACE, rows))


def parameters(dataset):
    return [SPACE.validate(case["campaign_parameters"]) for case in dataset.case_metadata]


def features(rows):
    """Equivalent-area radius, an explicit extrapolation assumption for non-circles."""
    return np.array(
        [
            [
                (p["left"] * np.sqrt(p["aspect"]) - 0.15) / 0.2,
                (p["right"] * np.sqrt(p["aspect"]) - 0.15) / 0.2,
                (p["spacing"] - 1) / 0.6,
            ]
            for p in map(SPACE.validate, rows)
        ]
    )


def predict(dataset, rows, length=0.5, outputs=("u", "vm")):
    x = features(parameters(dataset))
    query = features(rows)

    def kernel(a):
        d2 = ((a[:, None, :] - x[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * length**2))

    weights = np.linalg.solve(kernel(x) + 1e-7 * np.eye(len(x)), kernel(query).T).T
    fields = {}
    for key in outputs:
        y = dataset.fields[key]
        fields[key] = np.tensordot(weights, y - y.mean(0), axes=1) + y.mean(0)
        if not np.isfinite(fields[key]).all():
            raise ValueError("Nonfinite field prediction.")
    return fields


def select(pool, training, arm, batch):
    if not 0 <= batch < 4 or training.case_count != 8 + 4 * batch:
        raise ValueError("Unexpected training allowance.")
    if arm == "fixed":
        start = 8 + batch * 4
        return campaigns.explicit(
            SPACE, [case.parameters for case in pool.cases[start : start + 4]]
        )
    options = {}
    if arm == "guided":
        eligible = {
            c.case_id: c.parameters for c in pool.cases if c.case_id not in training.case_ids
        }
        members = [
            predict(training, eligible.values(), length) for length in (0.25, 0.50, 0.85)
        ]
        evidence = operator_ensemble_disagreement(members)
        options = {
            "score_source": "rbf(.25,.50,.85) disagreement v1",
            "scores": dict(zip(eligible, evidence.case_risk, strict=True)),
        }
    elif arm != "coverage":
        raise ValueError("Unknown acquisition strategy.")
    return campaign_acquisition_plan(
        pool, training=training, maximum_candidates=4, budget=4, **options
    )


def require_labels(dataset, expected):
    if parameters(dataset) != list(expected):
        raise ValueError("Design rows changed.")
    if not np.array_equal(dataset.coordinates["xy"], np.array([probes(p) for p in expected])):
        raise ValueError("Changed probe registration.")
    for name in SPACE.names:
        if not np.array_equal(
            dataset.parameters[name].reshape(-1), [p[name] for p in expected]
        ):
            raise ValueError("Dataset parameter columns changed.")
