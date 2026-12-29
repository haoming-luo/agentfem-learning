"""A local two-resolution conduction study with a fixed, repeated cost trial."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from active import activate, confirm, design, fit_pod, trial
from agentfem import campaigns, provenance, results

from agentfem_learning.acquisitions import AcquisitionLedger
from agentfem_learning.multifidelity import MultiFidelityFitter
from agentfem_learning.workbench import audit_field_trials


def midpoint(values):
    """Constant heat flux, eight piecewise constant conductivity cells."""
    x = (np.arange(8) + 0.5) / 8
    increments = 10 / (1 + values["a"] * x) / 8
    rise = np.interp(
        np.linspace(0, 1, 65), np.linspace(0, 1, 9), np.r_[0, np.cumsum(increments)]
    )
    return campaigns.CaseOutcome(
        {"tip_K": float(rise[-1])}, provenance={"rise_K": rise.tolist()}
    )


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    campaign, initial, study = design()
    space = study.pool.parameter_space
    low = campaigns.create(
        name="midpoint",
        parameter_space=space,
        evaluate=midpoint,
        outputs=campaign.outputs,
        scientific_inputs={
            "method": "midpoint:8:piecewise-linear:v1",
            "flux": 100,
            "conductivity": "10*(1+a*x)",
        },
    )
    samples = campaigns.explicit(
        space, (c.parameters for c in study.pool.cases if c.case_id not in study.reserved)
    )
    coarse = study.adapter.assemble(
        low.run(low.plan(samples), output_directory=root / "coarse")
    )
    multi = MultiFidelityFitter(
        coarse,
        partial(fit_pod, rank=4),
        partial(fit_pod, field="delta_rise"),
        assumption="Same graded rod, 100 W/m², insulated sides; 65 ordered centreline probes.",
    )
    study = replace(study, fitters={"fine": fit_pod, "corrected": multi})
    seed = study.adapter.assemble(campaign.run(initial, output_directory=root / "seed"))
    fitted = study.fit(seed)
    ledger = AcquisitionLedger.create(root / "acquisition", fitted, budget=4)
    for _ in range(2):
        plan = ledger.propose(fitted, maximum_candidates=2)
        # This example's explicit authorization is two batches of two unit-cost cases.
        if len(plan.case_ids) != 2 or plan.summary()["spent"] != 2:
            raise RuntimeError("Unexpected proposal.")
        fitted = ledger.refine(fitted, campaign, plan, expected_plan=plan.fingerprint)
    if ledger.restore(study, seed).fingerprint != fitted.training_id:
        raise RuntimeError("Acquisition replay differs.")
    confirmed = confirm(root, fitted)
    if not confirmed["accepted"]:
        raise RuntimeError(confirmed["status"])
    channel = activate(root, confirmed)
    preparation = perf_counter() - start

    trials, pins, seals = [], [], []
    for i in range(3):
        directory = root / f"repeat-{i + 1}"
        directory.mkdir()
        report = trial(
            directory, fitted, confirmed, channel, preparation_seconds=preparation, measure=True
        )
        meta = provenance.read_verified_manifest(
            directory / "result.json", expected_seal=report["seal"]
        )["metadata"]
        trials.append(
            (meta["field_run"], meta["online_with_checks_seconds"], meta["baseline_seconds"])
        )
        pins.append(report["run_id"])
        seals.append(report["seal"])
    audit = audit_field_trials(trials, expected_runs=pins, preparation_seconds=preparation)
    result = results.SimulationResult("two-fidelity-rod")
    result.metadata.update(
        coarse=coarse.fingerprint,
        coarse_count=coarse.case_count,
        fine_count=fitted.training.case_count,
        acquisition=ledger.summary(),
        trials=seals,
        audit=audit,
        selection=confirmed["selection"],
        evaluation_id=confirmed["evaluation_id"],
    )
    seal = provenance.verify_manifest(result.write_manifest(root / "result.json"))
    if not seal.verified:
        raise RuntimeError("Invalid study manifest.")
    return {
        "chosen": confirmed["selection"]["selected"],
        "fine": fitted.training.case_count,
        "coarse": coarse.case_count,
        "rounds": len(ledger.summary()["rounds"]),
        "seal": seal.seal_id,
        "status": audit["status"],
        "speedup": audit.get("speedup"),
        "break_even_cohorts": audit.get("break_even_cohorts"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(run(parser.parse_args().directory), indent=2))
