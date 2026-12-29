"""Coarse-only training groups count, even without a matching fine label."""

from dataclasses import replace

import numpy as np
import pytest
import test_workbench
from agentfem import learning
from test_pool_acquisition import designs, make_campaign
from test_workbench import recipe, request, target

from agentfem_learning.multifidelity import MultiFidelityFitter

setup = test_workbench.setup

pytestmark = pytest.mark.skipif(
    not hasattr(learning, "evaluate_fields"), reason="requires field review"
)


def candidate(study, extra=((3, 1), (4, 1))):
    campaign = make_campaign(scientific_inputs={"mesh": "coarse"})
    raw = study.adapter.assemble(campaign.run(designs(campaign, [(2, 1), (1, 1), *extra])))
    coarse = replace(raw, fields={**raw.fields, "response": raw.fields["response"] * 1.25})

    def fit_delta(data):
        assert np.allclose(
            data.fields["delta_response"][:, 0, 0], -0.25 * data.parameters["radius"]
        )
        return recipe(-0.25)(data)

    return MultiFidelityFitter(coarse, recipe(1.25), fit_delta, "same coupons and probes")


def test_signed_residual_and_frozen_comparison(setup):
    campaign, study, training = setup
    fit = candidate(study)
    trial = replace(study, fitters={"multi": fit, "biased": recipe(1.1)})
    fitted = trial.fit(training)
    x = study.cases(study.validation)
    assert np.allclose(fitted.models["multi"](request(x))["response"], target(x)["response"])
    plan = fitted.propose(budget=1, maximum_candidates=1)
    refined = fitted.refine(campaign, plan, expected_plan=plan.fingerprint)
    assert refined.models["multi"].model_id != fitted.models["multi"].model_id
    args = {
        "validation": target(x),
        "load_calibration": target,
        "limits": {"response": {"worst_l2": 0.01}},
        "objective": ("response", "worst_l2"),
        "coverage": 0.5,
    }
    frozen = refined.evaluate(**args)
    result = refined.evaluate(**args, expected_plan=frozen["plan_id"], load_test=target)
    assert result["accepted"] and result["selection"]["selected"] == "multi"
    fit.coarse.fields["response"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="Coarse"):
        refined.evaluate(**args)


def test_coarse_group_leaks_contract_and_missing_pair(setup, tmp_path):
    campaign, study, training = setup
    for extra in [((5, 1),), ((8, 3),), ((10, 1),), ((7, 2),)]:
        with pytest.raises(ValueError, match="reserved|outside"):
            replace(study, fitters={"x": candidate(study, extra)}).fit(training)
    fit = candidate(study, ())

    def mismatched(d):
        sig = replace(recipe(1)(d).signature, layout="wrong")
        return sig.bind(target, signature=sig, revision="wrong")

    with pytest.raises(ValueError, match="signature"):
        replace(fit, fit_delta=mismatched)(training)
    fitted = replace(study, fitters={"x": fit}).fit(training)
    with pytest.raises(ValueError, match="Missing coarse"):
        fitted.propose(budget=1, maximum_candidates=1, disagreement=False)
    plan = study.fit(training).propose(budget=1, maximum_candidates=1, disagreement=False)
    with pytest.raises(ValueError, match="Missing coarse"):
        fitted.refine(
            campaign, plan, expected_plan=plan.fingerprint, output_directory=tmp_path / "no"
        )
    assert not (tmp_path / "no").exists()
