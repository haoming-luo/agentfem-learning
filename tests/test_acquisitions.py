"""An interrupted batch must never buy the same labels again on resume."""

from dataclasses import replace

import pytest
import test_workbench
from agentfem import learning

from agentfem_learning.acquisitions import AcquisitionLedger

setup = test_workbench.setup

pytestmark = pytest.mark.skipif(
    not hasattr(learning, "evaluate_fields"), reason="requires field review"
)


def test_paid_rounds_reopen_and_changed_inputs(setup, tmp_path):
    campaign, study, seed = setup
    first = study.fit(seed)
    costs = {c.case_id: 2 for c in study.pool.cases}
    ledger = AcquisitionLedger.create(tmp_path / "rounds", first, budget=4, costs=costs)
    with pytest.raises(FileExistsError):
        AcquisitionLedger.create(ledger.directory, first, budget=99)
    with pytest.raises(ValueError, match="identity"):
        replace(ledger, identity="untrusted").summary()
    cheap = first.propose(budget=4, maximum_candidates=1)
    with pytest.raises(ValueError, match="price"):
        ledger.refine(first, campaign, cheap, expected_plan=cheap.fingerprint)
    plan = ledger.propose(first, maximum_candidates=1)
    alternate = AcquisitionLedger.create(tmp_path / "other", first, budget=4, costs=costs)
    with pytest.raises(ValueError, match="Different ledger"):
        alternate.refine(first, campaign, plan, expected_plan=plan.fingerprint)
    assert alternate.summary()["spent"] == 0
    with pytest.raises(ValueError, match="original acquisition ledger"):
        first.refine(campaign, plan, expected_plan=plan.fingerprint)
    changed = replace(study, fitters={"replacement": study.fitters["exact"]}).fit(seed)
    with pytest.raises(ValueError, match="candidate models"):
        ledger.refine(changed, campaign, plan, expected_plan=plan.fingerprint)
    with pytest.raises(ValueError, match="approved"):
        ledger.refine(first, campaign, plan, expected_plan="no")
    assert ledger.summary()["spent"] == 0
    second = ledger.refine(first, campaign, plan, expected_plan=plan.fingerprint)
    resumed = AcquisitionLedger(ledger.directory, ledger.identity)
    assert resumed.summary()["remaining"] == 2
    restored = resumed.restore(study, seed)
    assert restored.fingerprint == second.training_id
    with pytest.raises(ValueError, match="Stale"):
        resumed.refine(first, campaign, plan, expected_plan=plan.fingerprint)
    next_plan = resumed.propose(second, maximum_candidates=3)
    assert len(next_plan.case_ids) == 1 and next_plan.case_ids != plan.case_ids
    final = resumed.refine(second, campaign, next_plan, expected_plan=next_plan.fingerprint)
    assert resumed.restore(study, seed).fingerprint == final.training_id
    assert (
        resumed.summary()["spent"] == 4
        and not resumed.propose(final, maximum_candidates=1).case_ids
    )
    with pytest.raises(ValueError, match="study"):
        resumed.restore(replace(study, calibration=study.test, test=study.calibration), seed)
    path = ledger.directory / plan.fingerprint / "labels" / "manifest.json"
    path.write_text(
        path.read_text().replace(ledger.summary()["rounds"][0]["addition"], "changed")
    )
    with pytest.raises(ValueError, match="fingerprint"):
        resumed.restore(study, seed)


def test_interleaved_worker_and_failed_solve_do_not_refund(setup, tmp_path, monkeypatch):
    campaign, study, seed = setup
    fitted = study.fit(seed)
    ledger = AcquisitionLedger.create(tmp_path / "batch", fitted, budget=2)
    peer = AcquisitionLedger(ledger.directory, ledger.identity)
    plan = ledger.propose(fitted, maximum_candidates=1)
    original = type(campaign).run

    def fail(*args, **kwargs):
        assert peer.summary()["remaining"] == 1
        with pytest.raises(ValueError, match="Outstanding"):
            peer.refine(fitted, campaign, plan, expected_plan=plan.fingerprint)
        raise RuntimeError("worker failed")

    monkeypatch.setattr(type(campaign), "run", fail)
    with pytest.raises(RuntimeError, match="worker failed"):
        ledger.refine(fitted, campaign, plan, expected_plan=plan.fingerprint)
    assert ledger.summary()["rounds"][0]["status"] == "failed"
    assert ledger.restore(study, seed).fingerprint == seed.fingerprint
    with pytest.raises(ValueError, match="attempted"):
        peer.refine(fitted, campaign, plan, expected_plan=plan.fingerprint)
    monkeypatch.setattr(type(campaign), "run", original)
    follow = peer.propose(fitted, maximum_candidates=2)
    assert len(follow.case_ids) == 1 and follow.case_ids != plan.case_ids
    peer.refine(fitted, campaign, follow, expected_plan=follow.fingerprint)
    assert ledger.summary()["remaining"] == 0


def test_refit_failure_keeps_paid_data(setup, tmp_path):
    campaign, study, seed = setup

    def fragile(data):
        if data.case_count > seed.case_count:
            raise RuntimeError("training interrupted")
        return study.fitters["exact"](data)

    fitted = replace(study, fitters={"a": fragile}).fit(seed)
    ledger = AcquisitionLedger.create(tmp_path / "batch", fitted, budget=1)
    plan = ledger.propose(fitted, maximum_candidates=1, disagreement=False)
    with pytest.raises(RuntimeError, match="training interrupted"):
        ledger.refine(fitted, campaign, plan, expected_plan=plan.fingerprint)
    assert ledger.summary()["remaining"] == 0
    assert study.fit(ledger.restore(study, seed)).training.case_ids == (
        *seed.case_ids,
        *plan.case_ids,
    )
