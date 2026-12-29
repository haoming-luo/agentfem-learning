"""A project-owned predictor can use the workbench without an extension."""

from dataclasses import replace

import numpy as np
import pytest
from agentfem import learning
from test_pool_acquisition import designs, make_campaign, operator

from agentfem_learning.workbench import FieldStudy

pytestmark = pytest.mark.skipif(
    not hasattr(learning, "evaluate_fields"), reason="requires field review"
)


def request(cases):
    return {k: np.array([c.parameters[k] for c in cases]) for k in ("radius", "load")}


def target(cases):
    q = request(cases)
    return {"response": np.repeat((q["radius"] * q["load"])[:, None], 2, axis=1)}


def recipe(factor):
    def fit(data):
        signature = learning.FieldSignature(
            inputs=(
                learning.FieldEncoding("radius", "input", "mm", shape=()),
                learning.FieldEncoding("load", "input", "MPa", shape=()),
            ),
            outputs=(learning.FieldEncoding("response", "output", "1", shape=(2,)),),
            layout="coupon",
        )

        def predict(q):
            return {
                "response": np.repeat((q["radius"] * q["load"] * factor)[:, None], 2, axis=1)
            }

        return signature.bind(
            predict, revision=f"{data.sample_fingerprint}:{factor}", signature=signature
        )

    return fit


@pytest.fixture
def setup():
    campaign = make_campaign(scientific_inputs={"mesh": "fixed"})
    pool = designs(campaign, [(x, 1) for x in range(1, 11)] + [(8, 3)])
    ids = tuple(c.case_id for c in pool.cases)
    study = FieldStudy(
        pool,
        operator(),
        request,
        {"exact": recipe(1), "biased": recipe(1.1)},
        validation=ids[4:6],
        calibration=ids[6:8],
        test=ids[8:10],
        group_axes=("radius",),
    )
    training = study.adapter.assemble(campaign.run(designs(campaign, [(1, 1), (2, 1)])))
    return campaign, study, training


def test_plan_refit_and_freeze(setup, tmp_path):
    campaign, study, training = setup
    fitted = study.fit(training)
    plan = fitted.propose(budget=3, maximum_candidates=4, batch_size=1)
    assert plan.summary()["spent"] == 2
    assert plan.case_ids == fitted.propose(budget=3, maximum_candidates=4).case_ids
    assert {c.parameters["radius"] for c in study.cases(plan.case_ids)} == {3, 4}
    assert not fitted.propose(budget=0, maximum_candidates=1).case_ids
    forbidden = tmp_path / "forbidden"
    with pytest.raises(ValueError, match="approved"):
        fitted.refine(campaign, plan, expected_plan="wrong", output_directory=forbidden)
    assert not forbidden.exists()
    next_fit = fitted.refine(campaign, plan, expected_plan=plan.fingerprint)
    assert next_fit.training.case_count == 4 and training.case_count == 2
    assert not next_fit.propose(budget=1, maximum_candidates=1).case_ids
    with pytest.raises(ValueError):
        next_fit.refine(campaign, plan, expected_plan=plan.fingerprint)
    options = {
        "validation": target(study.cases(study.validation)),
        "load_calibration": target,
        "limits": {"response": {"worst_l2": 0.02}},
        "objective": ("response", "worst_l2"),
        "coverage": 0.5,
    }
    frozen = next_fit.evaluate(**options)
    assert frozen["status"] == "frozen" and not frozen["accepted"]
    with pytest.raises(ValueError, match="Frozen"):
        next_fit.evaluate(**options, expected_plan="changed", load_test=lambda c: pytest.fail())
    final = next_fit.evaluate(**options, expected_plan=frozen["plan_id"], load_test=target)
    assert final["accepted"] and final["selection"]["selected"] == "exact"
    assert (
        learning.field_review_summary(final, expected_evaluation=final["evaluation_id"])[
            "status"
        ]
        == "passed"
    )


def test_reject_cross_partition_or_modified_inputs(setup):
    _, study, training = setup
    with pytest.raises(ValueError, match="overlap"):
        replace(study, test=(study.pool.cases[-1].case_id,))
    with pytest.raises(ValueError, match="Duplicate"):
        replace(study, fitters={"x": recipe(1), "y": recipe(1)}).fit(training)
    with pytest.raises(ValueError, match="parameters"):
        study.fit(
            replace(training, parameters={**training.parameters, "radius": np.array([5, 6])})
        )
    fitted = study.fit(training)
    training.fields["response"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="changed"):
        fitted.propose(budget=1, maximum_candidates=1)


def test_aliased_input_rejected_before_a_solve(setup, tmp_path):
    campaign, study, training = setup

    def alias(cases):
        q = request(cases)
        q["radius"][q["radius"] == 3] = 5  # A candidate now aliases a validation request.
        return q

    fitted = replace(study, request=alias).fit(training)
    plan = fitted.propose(budget=2, maximum_candidates=2, disagreement=False)
    destination = tmp_path / "unapproved"
    with pytest.raises(ValueError, match="same physical request"):
        fitted.refine(campaign, plan, expected_plan=plan.fingerprint, output_directory=destination)
    assert not destination.exists()
