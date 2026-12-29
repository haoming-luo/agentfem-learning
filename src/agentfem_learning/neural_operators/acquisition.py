"""Choose a small batch from an unlabelled Campaign plan. No solver calls."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral, Real

import numpy as np
from agentfem import campaigns, datasets


def _canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_scalar,
    )


def _scalar(item):
    if isinstance(item, np.generic):
        return item.item()
    raise TypeError(f"Unsupported receipt value: {type(item).__name__}")


def _digest(value):
    return sha256(_canonical(value).encode()).hexdigest()


def _credits(value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"Expected integer credits or count >= {minimum}.")
    return int(value)


def _ids(values, pool):
    if isinstance(values, str):
        raise TypeError("Expected a collection of case IDs.")
    seq = tuple(values)
    if len(set(seq)) != len(seq) or not set(seq).issubset(pool):
        raise ValueError("Duplicate or unknown Campaign case IDs.")
    return frozenset(seq)


def _risk(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError("Scores must be non-negative finite numbers.")
    return float(value)


@dataclass(frozen=True, init=False)
class CampaignAcquisitionPlan:
    """Detached selection receipt. Keep the original pool and score table for replay."""

    _record: str

    def __init__(self):
        raise TypeError("Recompute with campaign_acquisition_plan(), then verify the archive.")

    @classmethod
    def _create(cls, record):
        result = object.__new__(cls)
        object.__setattr__(result, "_record", _canonical(record))
        return result

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(row["case_id"] for row in self.summary()["selected"])

    @property
    def fingerprint(self) -> str:
        return sha256(self._record.encode()).hexdigest()

    def summary(self):
        return {**json.loads(self._record), "fingerprint": self.fingerprint}

    def verify(self, archived):
        """Compare a stored receipt against this independently recomputed decision."""
        if _canonical(archived) != _canonical(self.summary()):
            raise ValueError("Acquisition receipt differs from replay.")

    def sampling_plan(self, parameter_space):
        """Lower only the selected cases to explicit Campaign samples."""
        record = self.summary()
        if _digest(parameter_space.summary()) != record["space_fingerprint"]:
            raise ValueError("Campaign parameter space changed after acquisition planning.")
        if not record["selected"]:
            raise ValueError("An empty acquisition plan cannot create a SamplingPlan.")
        return campaigns.explicit(
            parameter_space,
            (row["parameters"] for row in record["selected"]),
            metadata={"source": "agentfem-learning", "acquisition_plan": record},
        )


def campaign_acquisition_plan(
    pool: campaigns.CampaignPlan,
    *,
    budget: int,
    maximum_candidates: int,
    training=None,
    observed_ids=(),
    pending_ids=(),
    reserved_ids=(),
    reserved_axes=(),
    scores: Mapping[str, float] | None = None,
    score_source: str | None = None,
    costs: Mapping[str, int] | None = None,
    minimum_spacing: float = 0.0,
) -> CampaignAcquisitionPlan:
    """Greedy normalized distance times bounded disagreement, per integer credit.

    Include observed, pending and reserved cases in the unlabelled pool.
    Bind training for adapter.acquire(); use observed_ids for planning alone.
    Costs and scores must cover exactly the remaining eligible IDs. With
    reserved_axes, all cases sharing a reserved group are ineligible.
    The budget is *remaining* credit after existing commitments. This is a
    suggestion, not a debit, authorization, scheduler or uncertainty bound.
    """
    if not isinstance(pool, campaigns.CampaignPlan):
        raise TypeError("Bind a SamplingPlan to a Campaign before selection.")
    budget = _credits(budget, 0)
    maximum_candidates = _credits(maximum_candidates, 1)
    minimum_spacing = _risk(minimum_spacing)
    source = score_source
    if scores is not None and (not isinstance(source, str) or not source.strip()):
        raise ValueError("Specify score_source for disagreement-based acquisition.")
    if scores is None and source is not None:
        raise ValueError("score_source requires scores.")

    space = pool.parameter_space
    samples = {}
    for case in pool.cases:
        values = space.validate(case.parameters)
        if case.case_id in samples:
            raise ValueError("Duplicate case ID in the acquisition pool.")
        if campaigns.case_id(pool.name, values) != case.case_id:
            raise ValueError("Campaign case ID does not match its parameters.")
        samples[case.case_id] = values
    if training is not None:
        if not isinstance(training, datasets.ScientificFieldDataset):
            raise TypeError("training must be a ScientificFieldDataset.")
        if tuple(observed_ids):
            raise ValueError("Specify training or observed_ids, not both.")
        observed_ids = training.case_ids
    observed, pending, reserved = (
        _ids(ids, samples) for ids in (observed_ids, pending_ids, reserved_ids)
    )
    if isinstance(reserved_axes, str):
        raise TypeError("reserved_axes must be a sequence of parameter names.")
    axes = tuple(reserved_axes)
    if len(set(axes)) != len(axes) or not set(axes).issubset(space.names):
        raise ValueError("Invalid reserved_axes in Campaign parameter space.")

    def group(key):
        return tuple(samples[key][axis] for axis in axes)

    groups = {group(key) for key in reserved}
    blocked = {key for key in samples if group(key) in groups} if axes else reserved
    if observed & pending or (observed | pending) & blocked:
        raise ValueError("Observed, pending and reserved groups must be disjoint.")
    eligible = sorted(set(samples) - blocked - observed - pending)
    for label, table in (("scores", scores), ("costs", costs)):
        if table is not None and (
            not isinstance(table, Mapping) or set(table) != set(eligible)
        ):
            raise ValueError(f"{label} must match exactly the eligible case IDs.")
    prices = {key: _credits(costs[key], 1) if costs is not None else 1 for key in eligible}
    risk = {key: _risk(scores[key]) if scores is not None else 0.0 for key in eligible}
    scale = max(risk.values(), default=0.0) or 1.0
    features = {key: space.encode(row) for key, row in samples.items()}
    if len({tuple(row) for row in features.values()}) != len(samples):
        raise ValueError("Duplicate encoded designs in the acquisition pool.")
    if any(not np.isfinite(row).all() for row in features.values()):
        raise ValueError("Non-finite design features.")
    # O(n d) working storage: update one nearest-distance vector, never an n² matrix.
    design = np.asarray([features[key] for key in eligible])
    distance = np.full(len(eligible), np.inf)

    def anchor(key):
        if eligible:
            np.minimum(distance, np.linalg.norm(design - features[key], axis=1), out=distance)

    for key in sorted(observed | pending):
        anchor(key)
    selected = []
    remaining = budget
    while len(selected) < maximum_candidates:
        best = None
        for index, key in enumerate(eligible):
            if prices[key] > remaining or distance[index] <= minimum_spacing:
                continue
            nearest = float(distance[index]) if np.isfinite(distance[index]) else None
            priority = (
                (nearest if nearest is not None else 1.0)
                * (1 + risk[key] / scale)
                / prices[key]
            )
            if best is None or priority > best[0]:
                best = (priority, key, nearest)
        if best is None:
            break
        priority, key, nearest = best
        remaining -= prices[key]
        selected.append(
            {
                "case_id": key,
                "parameters": samples[key],
                "cost": prices[key],
                "score": risk[key],
                "nearest": nearest,
                "priority": priority,
            }
        )
        anchor(key)
    return CampaignAcquisitionPlan._create(
        {
            "kind": "campaign_acquisition_v1",
            "campaign": pool.name,
            "training_fingerprint": training.fingerprint if training is not None else None,
            "space_fingerprint": _digest(space.summary()),
            "pool_fingerprint": _digest(samples),
            "observed_ids": sorted(observed),
            "pending_ids": sorted(pending),
            "reserved_ids": sorted(reserved),
            "reserved_axes": axes,
            "eligible_count": len(eligible),
            "score_source": source,
            "ranking_fingerprint": _digest([prices, risk]),
            "minimum_spacing": minimum_spacing,
            "maximum_candidates": maximum_candidates,
            "budget": budget,
            "spent": budget - remaining,
            "selected": selected,
        }
    )
