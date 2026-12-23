"""Check FEM label sensitivity on registered probes before interpreting model errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import campaigns, convergence, datasets
from case import solve

SIZES = (0.163, 0.249, 0.337)
MESH_SIZES = (0.035, 0.0175, 0.00875)


def reference_study(root, family, *, sizes=SIZES, mesh_sizes=MESH_SIZES):
    def evaluate(values):
        points, disp, stress = solve(family, values["size"], 1e6, h=values["h"])
        return campaigns.CaseOutcome(
            outputs={"probe_peak": float(np.max(stress))},
            provenance={
                "registered_probes": points.tolist(),
                "displacement": disp.tolist(),
                "stress": stress.tolist(),
            },
        )

    space = campaigns.ParameterSpace.create(
        campaigns.RealParameter("size", 0.15, 0.35, unit="m"),
        campaigns.RealParameter("h", min(mesh_sizes), max(mesh_sizes), unit="m"),
    )
    campaign = campaigns.create(
        name=f"resolution_{family}",
        parameter_space=space,
        outputs=(datasets.Quantity("probe_peak", unit="Pa"),),
        evaluate=evaluate,
        scientific_inputs={
            "solver": Path(__file__).with_name("case.py"),
            "family": family,
            "load_Pa": 1e6,
            "assumption": "plane stress, P2, P1 recovered equivalent stress",
        },
    )
    plan = campaigns.explicit(
        space, tuple({"size": s, "h": h} for s in sizes for h in mesh_sizes)
    )
    directory = root / family
    report = campaign.run(plan, output_directory=directory)
    if report.failed or not report.scientific_inputs["complete"]:
        raise RuntimeError("Incomplete FEM evidence; inspect the campaign.")
    checks = []
    for size in sizes:
        certificate = convergence.audit(
            report,
            axes=(convergence.axis("h", fixed={"size": size}),),
            observables=(
                convergence.observable(
                    "registered_probes", source="provenance", comparison="exact"
                ),
                convergence.observable(
                    "stress", source="provenance", tolerance=0.01, unit="Pa"
                ),
                convergence.observable(
                    "displacement", source="provenance", tolerance=0.005, unit="m"
                ),
                convergence.observable("probe_peak", tolerance=0.02, unit="Pa"),
            ),
        )
        target = directory / f"resolution-{size}.json"
        if target.exists():
            if (
                json.loads(target.read_bytes())["certificate_id"]
                != certificate.summary()["certificate_id"]
            ):
                raise ValueError("Use a fresh directory for changed evidence.")
        else:
            certificate.write(target)
        checks.append(
            {
                "size_m": size,
                "accepted": certificate.passed,
                "certificate_id": certificate.summary()["certificate_id"],
                "metrics": {c.observable: c.metric for c in certificate.checks},
            }
        )
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--refine-bracket",
        action="store_true",
        help="Check all three brackets separately at 17.5, 8.75 and 5 mm.",
    )
    args = parser.parse_args()
    target = args.root / "resolution.json"
    if target.exists():
        raise FileExistsError(target)
    studies = {}
    families = ("bracket",) if args.refine_bracket else ("pipe", "plate", "bracket")
    for family in families:
        studies[family] = reference_study(
            args.root,
            family,
            mesh_sizes=(0.0175, 0.00875, 0.005) if args.refine_bracket else MESH_SIZES,
        )
        print(family, studies[family], flush=True)
    with target.open("x") as stream:
        json.dump(studies, stream, allow_nan=False, indent=2)
    raise SystemExit(
        0 if all(r["accepted"] for cases in studies.values() for r in cases) else 1
    )
