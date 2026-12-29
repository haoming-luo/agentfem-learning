"""One thermal design pool: acquire, retrain, confirm and route a new cohort."""

import argparse
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from agentfem import campaigns, datasets, learning, provenance, results
from field_run import compare, integrate
from rod import problem, rod_fem
from run import check

from agentfem_learning.neural_operators import NeuralOperatorCampaignAdapter
from agentfem_learning.reduced import KernelFieldRegressor, PODInterpolator
from agentfem_learning.workbench import FieldStudy, assess_field_cost


def evaluate(values):
    q = {"a": np.array([values["a"]])}
    y = rod_fem(q)["rise"][0]
    if not np.isfinite(y).all() or max(compare(q, {"rise": y[None]}).values()) > 0.0001:
        raise ValueError("Reference disagrees with independent heat-flux integration.")
    return campaigns.CaseOutcome({"tip_K": float(y[-1])}, provenance={"rise_K": y.tolist()})


def extract(case, outcome):
    x = np.linspace(0, 1, 65)
    return datasets.FieldCaseData(
        fields={
            "conductivity": 10 * (1 + case.parameters["a"] * x)[None, :],
            "rise": np.asarray(outcome.provenance["rise_K"])[None, :],
        },
        coordinates={"x": x[:, None]},
    )


def request(cases):
    return {"a": np.array([row.parameters["a"] for row in cases])}


def reference(cases):
    return {"rise": np.concatenate([integrate(request([row]))["rise"] for row in cases])}


def fit_pod(training, *, field="rise", rank=2):
    a = training.parameters["a"]
    order = np.argsort(a)
    model = PODInterpolator.fit(a[order], training.fields[field][order, 0], rank=rank)
    spec = problem()
    return spec.bind(
        lambda q: {"rise": model(q["a"])},
        revision=provenance.content_fingerprint(model.summary()),
        signature=spec,
    )


def fit_kernel(training):
    model = KernelFieldRegressor.fit(
        training.parameters["a"][:, None],
        {"rise": training.fields["rise"][:, 0]},
        length_scale=0.15,
        regularization=1e-6,
    )
    spec = problem()
    return spec.bind(
        lambda q: model(q["a"][:, None]),
        revision=model.summary()["fingerprint"],
        signature=spec,
    )


def design(initial=range(200, 4201, 1000)):
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("a", 0.0, 1.0, unit="1"))
    campaign = campaigns.create(
        name="rod",
        parameter_space=space,
        evaluate=evaluate,
        outputs=(datasets.Quantity("tip_K", unit="K"),),
        scientific_inputs={
            "problem": problem().summary(),
            "mesh": [128, 16],
            "element": "Q1",
            "conductivity": "10*(1+a*x)",
            "probe_check": "Gauss8, rel 1e-4",
        },
    )

    def plan(values):
        return campaign.plan(campaigns.explicit(space, ({"a": v / 10000} for v in values)))

    validation = (411, 1234, 3007, 3999)
    # Keep the original small pilot out of both new partitions.
    pilot = {*range(233, 4200, 137), *range(303, 4200, 167)}
    available = sorted(
        set(range(201, 4200))
        - pilot
        - set(validation)
        - set(range(200, 4201, 100))
        - {1173, 2063, 4073}
    )
    shuffled = np.random.default_rng(2026).permutation(available).tolist()
    calibration, test = shuffled[:199], shuffled[199:399]
    pool = plan((*range(200, 4201, 100), *validation, *calibration, *test))

    def ids(values):
        return tuple(c.case_id for c in plan(values).cases)

    def field(name, role, unit):
        return learning.FieldEncoding(
            name,
            role,
            unit,
            shape=(1, 65),
            representation="point_samples",
            mesh_policy="registered_mesh_family",
        )

    adapter = NeuralOperatorCampaignAdapter(
        specification=learning.NeuralOperatorSpec(
            architecture="rod_field_baselines",
            inputs=(field("conductivity", "input", "W/(m K)"),),
            outputs=(field("rise", "output", "K"),),
            boundary_encoding="fixed rod heat flux",
            parameter_inputs=("a",),
        ),
        extract=extract,
        coordinate_names=("x",),
        metadata={"coordinate_unit": "m"},
    )
    study = FieldStudy(
        pool,
        adapter,
        request,
        {"pod": fit_pod, "kernel": fit_kernel},
        validation=ids(validation),
        calibration=ids(calibration),
        test=ids(test),
    )
    return campaign, plan(initial), study


def run(root, *, measure=False):
    campaign, initial, study = design()
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    training = study.adapter.assemble(campaign.run(initial, output_directory=root / "initial"))
    first = study.fit(training)
    plan = first.propose(budget=4, maximum_candidates=4)
    # This local example explicitly authorizes four additional unit-cost solves.
    # In a reviewed run obtain the approved fingerprint from the project owner.
    fitted = first.refine(
        campaign, plan, expected_plan=plan.fingerprint, output_directory=root / "additional"
    )
    confirmed = confirm(root, fitted)
    if not confirmed["accepted"]:
        return {"status": confirmed["status"], "activated": False}
    channel = activate(root, confirmed)
    return trial(
        root,
        fitted,
        confirmed,
        channel,
        preparation_seconds=perf_counter() - start,
        measure=measure,
        acquisition=plan.summary(),
        initial_fit_seconds=dict(first.fit_seconds),
    )


def confirm(root, fitted):
    study = fitted.study
    review = {
        "validation": reference(study.cases(study.validation)),
        "load_calibration": reference,
        "limits": {"rise": {"worst_l2": 0.002, "peak_relative": 0.002}},
        "objective": ("rise", "worst_l2"),
        "coverage": 0.9,
        "confidence": 0.95,
    }
    frozen = fitted.evaluate(**review)
    if frozen["status"] != "frozen":
        raise RuntimeError(frozen["status"])
    confirmed = fitted.evaluate(**review, expected_plan=frozen["plan_id"], load_test=reference)
    (root / "evaluation.json").write_text(json.dumps(confirmed, allow_nan=False))
    return confirmed


def activate(root, confirmed):
    return learning.ModelReleases.create(
        root / "project.sqlite", project="rod", policy_id="rod:02-42:monotone:one-call:v1"
    ).activate_fields(confirmed, expected_evaluation=confirmed["evaluation_id"])


def trial(root, fitted, confirmed, channel, *, preparation_seconds, measure, **metadata):
    prepared = perf_counter()
    model = fitted.models[confirmed["selection"]["selected"]]
    spec = problem()
    high = spec.bind(rod_fem, signature=spec, revision="rod:Q1:128x16:v1")
    budget = learning.SolveBudget(2 if measure else 1)
    queries = [{"a": np.array([a])} for a in (0.1173, 0.2063, 0.4073, 0.4713, 0.5713)]
    expected = [spec.request_id(q) for q in queries]
    answers = [
        channel.route(
            q,
            model=model,
            domain=lambda q: 0.02 <= q["a"][0] <= 0.42,
            check=check,
            reference=high,
            reference_check=lambda x, y: max(compare(x, y).values()) <= 0.0001,
            budget=budget,
        )
        for q in queries
    ]
    result = results.SimulationResult("active-rod")
    if not measure:
        # Only plan a deferred job. No second allowance is created or spent here.
        worker = root / "reference"
        worker.mkdir()
        for filename in ("agentfem.toml", "rod.py"):
            shutil.copyfile(Path(__file__).with_name(filename), worker / filename)
        deferred = [i for i, d in enumerate(answers) if d.status == "deferred"]
        if len(deferred) == 1:
            i = deferred[0]
            arguments = ("--a", str(float(queries[i]["a"][0])))
            job = learning.FieldReviews.plan(answers[i], worker, arguments=arguments)
            result.metadata["deferred_review"] = job.summary()
    checks = {}
    for i, (q, decision) in enumerate(zip(queries, answers, strict=True)):
        if decision.prediction is None:
            continue
        y = decision.prediction.outputs
        result.add_history(
            f"rise_{i}",
            np.linspace(0, 1, 65),
            y["rise"][0],
            abscissa_name="x",
            abscissa_unit="m",
            unit="K",
        )
        if decision.status == "direct":
            checks[decision.request_id] = max(compare(q, y).values()) <= 0.002
    pin = channel.record_fields(
        result,
        answers,
        expected_requests=expected,
        evaluation=confirmed,
        budget=budget,
        direct_checks=checks,
    )
    elapsed = perf_counter() - prepared
    baseline = {}
    if measure:
        for key, q in zip(expected, queries, strict=True):
            before = perf_counter()
            if not max(compare(q, rod_fem(q)).values()) <= 0.0001:
                raise ValueError("Independent reference check failed.")
            baseline[key] = perf_counter() - before
    record = result.metadata["field_run"]
    cost = assess_field_cost(
        record,
        expected_run=pin,
        preparation_seconds=preparation_seconds,
        online_seconds=elapsed,
        reference_seconds=baseline,
    )
    result.metadata.update(
        **metadata,
        training_id=fitted.training_id,
        refit_seconds=dict(fitted.fit_seconds),
        preparation_seconds=preparation_seconds,
        online_with_checks_seconds=elapsed,
        baseline_seconds=baseline,
        cost=cost,
        requests=[float(q["a"][0]) for q in queries],
    )
    path = result.write_manifest(root / "result.json", include_histories=True)
    seal = provenance.verify_manifest(path)
    if not seal.verified:
        raise RuntimeError("Invalid field run")
    return {
        **learning.field_run_summary(record, expected_run=pin),
        "cost": cost,
        "seal": seal.seal_id,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--measure",
        action="store_true",
        help="Authorize two online references and five separate baseline solves.",
    )
    args = parser.parse_args()
    summary = run(args.directory, measure=args.measure)
    print(json.dumps(summary, indent=2))
    if summary.get("activated") is False:
        raise SystemExit(1)
