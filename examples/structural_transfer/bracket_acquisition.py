"""An equal-budget comparison of two sampling policies on a fixed bracket family."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from agentfem import campaigns, datasets, learning
from case import solve
from plate_campaign import field
from scipy.interpolate import PchipInterpolator, interp1d

from agentfem_learning.neural_operators import (
    NeuralOperatorCampaignAdapter,
    ParameterPathAcquisitionPlan,
    operator_ensemble_disagreement,
    parameter_candidate_acquisition_plan,
)


def experiment(root):
    # Both policies start with the same five FEM solutions. Audit geometries
    # are neither candidate locations nor inputs to the scoring rule.
    initial = np.linspace(0.15, 0.35, 5)
    reserved = np.linspace(0.153, 0.347, 16)
    pool = np.linspace(0.15, 0.35, 81)
    pool = pool[~np.isclose(pool[:, None], reserved).any(axis=1)]
    folder = str(root.resolve() / "probes")
    Path(folder).mkdir(parents=True, exist_ok=True)
    h = 0.035

    def evaluate(parameters):
        size = parameters["size"]
        points, u, vm = solve("bracket", size, 1e6, h=h)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as stream:
            np.savez_compressed(stream, points=points, u=u, vm=vm)
        tmp = Path(stream.name)
        path = tmp.with_name(hashlib.sha256(tmp.read_bytes()).hexdigest() + ".npz")
        tmp.replace(path)
        return campaigns.CaseOutcome(
            outputs={"peak": float(vm.max())}, artifacts={"data": str(path)}
        )

    def extract(case, outcome):
        with np.load(outcome.artifacts["data"], allow_pickle=False) as data:
            return datasets.FieldCaseData(
                fields={
                    "load": np.full((1, 192), 1e6),
                    "u": data["u"].T,
                    "vm": data["vm"][None],
                },
                coordinates={"probes": data["points"]},
            )

    space = campaigns.ParameterSpace.create(
        campaigns.RealParameter("size", 0.15, 0.35, unit="m")
    )
    campaign = campaigns.create(
        name="bracket_acquisition",
        parameter_space=space,
        evaluate=evaluate,
        outputs=(datasets.Quantity("peak", unit="Pa"),),
        scientific_inputs={"source": Path(__file__).with_name("case.py"), "mesh": h},
    )
    spec = learning.NeuralOperatorSpec(
        architecture="gino",
        inputs=(field("load", "input", "Pa"),),
        outputs=(field("u", "output", "m", 2), field("vm", "output", "Pa")),
        boundary_encoding="top fixed; downward end traction 1 MPa",
        parameter_inputs=("size",),
    )
    adapter = NeuralOperatorCampaignAdapter(spec, extract, coordinate_names=("probes",))
    initial_plan = campaigns.explicit(space, tuple({"size": x} for x in initial))
    base = adapter.assemble(campaign.run(initial_plan, output_directory=root / "initial"))

    def predict(data, sizes, method):
        order = np.argsort(data.parameters["size"])
        x = data.parameters["size"][order]
        return {k: method(x, data.fields[k][order], axis=0)(sizes) for k in ("u", "vm")}

    risk = operator_ensemble_disagreement(
        [predict(base, pool, m) for m in (interp1d, PchipInterpolator)]
    )
    plans = {
        "disagreement": parameter_candidate_acquisition_plan(
            "size",
            pool,
            risk.case_risk,
            existing_values=initial,
            maximum_candidates=4,
            minimum_spacing=0.01,
            reason="linear_vs_pchip",
        ),
        "uniform": ParameterPathAcquisitionPlan(
            "size",
            tuple((initial[1:] + initial[:-1]) / 2),
            (0.0,) * 4,
            strategy="uniform_bisection",
            reason="equal_budget_control",
        ),
    }
    predictions = {"initial": predict(base, reserved, PchipInterpolator)}
    receipts = {}
    for name, plan in plans.items():
        if len(plan.values) != 4:
            raise ValueError("Unequal acquisition budget.")
        result = adapter.acquire(
            campaign, base, plan, reserved_values=reserved, output_directory=root / name
        )
        result.training_dataset.write(root / name / "fields")
        predictions[name] = predict(result.training_dataset, reserved, PchipInterpolator)
        receipts[name] = result.summary()

    # The predictions are frozen before any reference solves.
    references = [solve("bracket", s, 1e6, h=h / 2) for s in reserved]
    truth = {
        "vm": np.stack([r[2] for r in references])[:, None],
        "u": np.stack([r[1].T for r in references]),
    }
    metrics = {}
    for name, values in predictions.items():
        metrics[name] = {}
        for key, ref in truth.items():
            error = np.linalg.norm(values[key] - ref, axis=(1, 2)) / np.linalg.norm(
                ref, axis=(1, 2)
            )
            metrics[name][key] = {
                "worst": float(error.max()),
                "median": float(np.median(error)),
                "worst_size": float(reserved[error.argmax()]),
            }
    return {
        "acquisition": receipts,
        "audit_sizes": reserved.tolist(),
        "metrics": metrics,
        "scope": "matched PCHIP predictors, equal training budget, refined FEM references",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if (args.root / "comparison.json").exists():
        raise FileExistsError("Choose a new experiment directory.")
    report = experiment(args.root)
    with (args.root / "comparison.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["metrics"])
