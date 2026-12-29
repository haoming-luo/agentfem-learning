"""A plan may recommend more labels but cannot execute a campaign or spend a budget."""

import json
from dataclasses import replace

import numpy as np
import pytest
from agentfem import campaigns, datasets, learning

from agentfem_learning.neural_operators import (
    CampaignAcquisitionPlan,
    NeuralOperatorCampaignAdapter,
    campaign_acquisition_plan,
)


def evaluate(values):
    return {"peak": values["radius"] * values["load"]}


def make_campaign(**kwargs):
    return campaigns.create(
        name="coupon",
        parameter_space=campaigns.ParameterSpace.create(
            campaigns.RealParameter("radius", 0, 10, unit="mm"),
            campaigns.RealParameter("load", 1, 100, unit="MPa", scale="log"),
        ),
        outputs=(datasets.Quantity("peak"),),
        evaluate=evaluate,
        **kwargs,
    )


def designs(problem, points):
    rows = [{"radius": x, "load": y} for x, y in points]
    return problem.plan(campaigns.explicit(problem.parameter_space, rows))


@pytest.fixture()
def pool():
    return designs(make_campaign(), [(0, 1), (5, 1), (0, 10), (10, 1), (10, 10), (5, 100)])


def choose(pool, **options):
    return campaign_acquisition_plan(pool, **{"budget": 2, "maximum_candidates": 3, **options})


def test_cost_coverage_spread_and_replay(pool):
    with pytest.raises(ValueError, match="(?i)duplicate"):
        choose(replace(pool, cases=(*pool.cases, pool.cases[0])))
    a, b, c, d, _e, f = [case.case_id for case in pool.cases]
    # Log 10 MPa and 5 mm are equally far from the seed (0, 1).
    options = {
        "observed_ids": [a],
        "reserved_ids": [d],
        "reserved_axes": ["radius"],
        "costs": {b: 1, c: 1, f: 3},
        "scores": {b: 0, c: 1, f: 0},
        "score_source": "pilot_v2",
    }
    plan = choose(pool, **options)
    assert plan.case_ids == (c, b)
    receipt = json.loads(json.dumps(plan.summary()))
    assert receipt["spent"] == 2
    assert receipt["selected"][0]["nearest"] == pytest.approx(0.5)
    assert receipt["selected"][1]["nearest"] == pytest.approx(0.5)
    reverse = designs(
        make_campaign(),
        [(p.parameters["radius"], p.parameters["load"]) for p in reversed(pool.cases)],
    )
    choose(reverse, **options).verify(receipt)
    assert choose(reverse).fingerprint == choose(pool).fingerprint
    receipt["selected"][0]["priority"] = 122
    with pytest.raises(ValueError, match="replay"):
        plan.verify(receipt)
    options["costs"][f] = 4
    with pytest.raises(ValueError, match="replay"):
        choose(pool, **options).verify(plan.summary())
    with pytest.raises(TypeError):
        CampaignAcquisitionPlan()


def test_full_pool_coverage_and_pending_work(pool):
    a, b, c, d, e, f = [case.case_id for case in pool.cases]
    assert choose(pool, observed_ids=[a], minimum_spacing=1.01).case_ids == (min(e, f),)
    plan = choose(pool, observed_ids=[a], pending_ids=[f])
    assert plan.case_ids[0] == d
    assert f not in plan.case_ids and a not in plan.case_ids
    assert len(choose(pool, maximum_candidates=1).case_ids) == 1
    for plan in (choose(pool, budget=0), choose(pool, reserved_ids=[a, b, c, d, e, f])):
        assert not plan.case_ids and plan.summary()["spent"] == 0
        with pytest.raises(ValueError, match="empty"):
            plan.sampling_plan(pool.parameter_space)


def test_categorical_distance_not_ordinal():
    space = campaigns.ParameterSpace.create(campaigns.ChoiceParameter("phase", ("a", "b", "c")))
    campaign = campaigns.create(
        name="categorical",
        parameter_space=space,
        evaluate=evaluate,
        outputs=(datasets.Quantity("peak"),),
    )
    pool = campaign.plan(campaigns.explicit(space, [{"phase": v} for v in "abc"]))
    a, b, c = [case.case_id for case in pool.cases]
    plan = choose(pool, observed_ids=[a])
    assert plan.case_ids == tuple(sorted([b, c]))
    assert [x["nearest"] for x in plan.summary()["selected"]] == pytest.approx([np.sqrt(2)] * 2)


@pytest.mark.parametrize(
    "options",
    [
        {"budget": True},
        {"budget": -2},
        {"budget": 1.25},
        {"maximum_candidates": 0},
        {"minimum_spacing": float("nan")},
        {"minimum_spacing": -1},
        {"observed_ids": ["bad"]},
        {"reserved_axes": ["unknown"]},
        {"pending_ids": "123"},
        {"scores": {}},
        {"costs": {}},
        {"score_source": "unknown"},
    ],
)
def test_invalid_pool_options(pool, options):
    with pytest.raises((ValueError, TypeError)):
        choose(pool, **options)


def test_no_score_leakage_or_incompatible_coordinates(pool):
    keys = [p.case_id for p in pool.cases]
    a, b, _c, d, e, _f = keys
    scores = dict.fromkeys(keys, 1)
    for options in (
        {"observed_ids": [a], "pending_ids": [a]},
        {"pending_ids": [d], "reserved_ids": [e], "reserved_axes": ["radius"]},
        {"reserved_ids": [a], "scores": scores, "score_source": "holdout"},
        {"scores": scores},
        {"scores": {**scores, a: float("inf")}, "score_source": "foo"},
        {"costs": {**scores, b: 0}},
        {"observed_ids": [a, a]},
    ):
        with pytest.raises(ValueError):
            choose(pool, **options)
    plan = choose(pool)
    radius, load = pool.parameter_space.parameters
    with pytest.raises(ValueError, match="space changed"):
        plan.sampling_plan(campaigns.ParameterSpace.create(replace(radius, unit="m"), load))
    pool.cases[-1].parameters["load"] = 75
    with pytest.raises(ValueError, match="ID"):
        choose(pool)
    with pytest.raises(ValueError, match="Duplicate encoded"):
        choose(designs(make_campaign(), [(0.0, 1), (-0.0, 1)]))


def operator():
    def encoding(name, role):
        return learning.FieldEncoding(
            name=name,
            role=role,
            unit="1",
            representation="point_samples",
            shape=(1, 2),
            mesh_policy="registered_mesh_family",
        )

    def extract(case, outcome):
        return datasets.FieldCaseData(
            fields={
                "source": np.ones((1, 2)),
                "response": np.full((1, 2), outcome.outputs["peak"]),
            },
            coordinates={"xy": np.eye(2)},
        )

    return NeuralOperatorCampaignAdapter(
        specification=learning.NeuralOperatorSpec(
            architecture="gino",
            inputs=(encoding("source", "input"),),
            outputs=(encoding("response", "output"),),
            boundary_encoding="fixed",
            parameter_inputs=("radius", "load"),
        ),
        extract=extract,
        coordinate_names=("xy",),
    )


@pytest.mark.skipif(
    not hasattr(campaigns.Campaign, "input_manifest"), reason="requires core campaign preflight"
)
def test_authorized_batch_round_trip(tmp_path, pool):
    campaign = make_campaign(scientific_inputs={"mesh": "v1"})
    initial = campaign.run(designs(campaign, [(0, 1)]))
    adapter = operator()
    training = adapter.assemble(initial)
    plan = choose(pool, training=training)
    target = tmp_path / "approved"
    merged = adapter.acquire(campaign, training, plan, output_directory=target)
    assert merged.acquired_case_ids == plan.case_ids
    assert merged.training_dataset.case_count == 3
    assert merged.summary()["kind"] == "campaign_dataset_acquisition"
    assert training.case_count == 1
    assert merged.training_dataset.case_ids == (*training.case_ids, *plan.case_ids)
    restored = datasets.ScientificFieldDataset.read(
        merged.training_dataset.write(tmp_path / "read")
    )
    assert restored.fingerprint == merged.training_dataset.fingerprint
    follow = choose(pool, training=restored)
    assert not set(follow.case_ids).intersection(restored.case_ids)
    forbidden = tmp_path / "forbidden"
    disguised = replace(restored, metadata={**restored.metadata, "coordinate_unit": "m"})
    with pytest.raises(ValueError, match="coordinates"):
        adapter.acquire(campaign, disguised, follow, output_directory=forbidden)
    # The original scientific contract is untouched, but the reported
    # Campaign now describes radii in another unit. Never run before checking.
    from copy import deepcopy

    metadata = deepcopy(restored.metadata)
    metadata["campaign_sampling"]["parameter_space"]["parameters"][0]["unit"] = "m"
    wrong = replace(restored, metadata=metadata)
    with pytest.raises(ValueError, match="units.*before acquisition"):
        adapter.acquire(campaign, wrong, choose(pool, training=wrong), output_directory=forbidden)
    with pytest.raises(ValueError, match="Conflicting units"):
        replace(adapter, metadata={"parameter_units": {"radius": "m"}}).assemble(initial)
    with pytest.raises(ValueError, match="observed IDs"):
        adapter.acquire(campaign, restored, plan, output_directory=forbidden)
    with pytest.raises(ValueError, match="Bind"):
        adapter.acquire(
            campaign,
            training,
            choose(pool, observed_ids=training.case_ids),
            output_directory=forbidden,
        )
    changed = replace(training, fields={**training.fields, "response": np.ones((1, 1, 2))})
    with pytest.raises(ValueError, match="Bind"):
        adapter.acquire(campaign, changed, plan, output_directory=forbidden)
    campaign.scientific_inputs["mesh"] = "v2"
    with pytest.raises(ValueError, match="before acquisition"):
        adapter.acquire(campaign, restored, follow, output_directory=forbidden)
    assert not forbidden.exists()
