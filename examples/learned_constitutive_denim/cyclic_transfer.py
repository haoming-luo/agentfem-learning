"""Separate cyclic protocol transfer study, not a rerank of the LP3 experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem.provenance import content_fingerprint
from coupon_comparison import fit_diagnostics, load_samples, stress_history
from scipy.optimize import least_squares

from agentfem_learning.learned_constitutive import compare_histories

PARTITIONS = {
    "fit": ["LP4_S1_C", "LP2_S1_C"],
    "validation": ["LP1_S1_C", "LP7_S1_C"],
    "held_out": ["LP9_S1_C", "LP10_S1_C"],
}


def recovery_history(strain, parameters):
    """Uniaxial Armstrong–Frederick; implicit recovery, stable quadratic root."""
    young, initial, isotropic, kinematic, gamma = parameters
    plastic = accumulated = backstress = 0.0
    stress = np.empty(len(strain))
    for i, total in enumerate(strain):
        trial = young * (total - plastic)
        excess = abs(trial - backstress) - initial - isotropic * accumulated
        if excess > 0:
            direction = np.sign(trial - backstress)
            # f(d) = excess - (E+H)d - (C-gamma*s*backstress)d/(1+gamma*d)
            a = (young + isotropic) * gamma
            b = young + isotropic + kinematic - gamma * (direction * backstress + excess)
            root = np.hypot(b, 2 * np.sqrt(a * excess))
            increment = 2 * excess / (root + b) if b >= 0 else (root - b) / (2 * a)
            plastic += direction * increment
            accumulated += increment
            backstress = (backstress + kinematic * direction * increment) / (
                1 + gamma * increment
            )
        stress[i] = young * (total - plastic)
    return stress * 1e6


def study(root, *, section="flange"):
    if section not in ("web", "flange", "plate"):
        raise ValueError("Select HEM320 web, flange or 15mm plate.")
    source = "15mm plate" if section == "plate" else "HEM320 " + section
    series = "WP3_PLT15_CRM12" if section == "plate" else None
    suffix = {"flange": "_C", "web": "_D", "plate": "_B"}[section]
    split = {
        key: [name.replace("_C", suffix) for name in names] for key, names in PARTITIONS.items()
    }
    if section == "plate":
        # Retain both the flagged specimens and the unflagged repeats.
        split["validation"].extend(["LP1_S2_B", "LP7_S2_B"])

    return compare_protocols(root, source, series, split)


def compare_protocols(
    root,
    source,
    series,
    split,
    *,
    use_index=False,
    coordinate="time_s",
    limits=None,
    validation_only=False,
    frozen=None,
):
    """Calibrate within one material series; never pool specimens between cohorts."""
    accessed = []

    def load(ids):
        records = load_samples(
            root,
            specimen_ids=ids,
            travel_limit=0.08,
            source=source,
            series=series,
            use_index=use_index,
            coordinate=coordinate,
        )
        accessed.extend(records)
        return records

    samples = load(split["fit"] + split["validation"])
    fits = {}

    def candidate(name, law, count):
        def fit(training):
            def errors(x):
                return np.concatenate(
                    [
                        (law(r.strain, x) - r.stress) / (1e6 * np.sqrt(r.point_count))
                        for r in training
                    ]
                )

            result = least_squares(
                errors,
                [200000, 380, 1000, 10000, 100][:count],
                bounds=(
                    [120000, 100, 0, 0, 0][:count],
                    [260000, 900, 30000, 150000, 2000][:count],
                ),
                x_scale="jac",
            )
            if not result.success:
                raise RuntimeError(result.message)
            fits[name] = {"parameters": result.x.tolist(), **fit_diagnostics(result)}
            return lambda time, strain: law(strain, result.x)

        return fit

    def open_test(ids):
        if frozen is not None and fits != frozen["fits"]:
            raise ValueError("Recomputed fits differ; refusing to open test specimens.")
        return load(ids)

    recipe = {
        "sources": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("cyclic_transfer.py", "coupon_comparison.py")
        },
        "section": source,
        "series": series,
        "coordinate": coordinate,
        "use_index": use_index,
    }
    report = compare_histories(
        samples,
        {
            "linear": candidate("linear", stress_history, 4),
            "recovery": candidate("recovery", recovery_history, 5),
        },
        **split,
        load_held_out=None if validation_only else open_test,
        validation_only=validation_only,
        candidate_ids={
            name: content_fingerprint({**recipe, "law": name})
            for name in ("linear", "recovery")
        },
        expected_selection=None if frozen is None else frozen["selection_id"],
        tolerance=0.05,
        limits=limits,
    )
    report.update(
        fits=fits,
        section=source,
        coordinate=coordinate,
        series=series,
        files={r.sample_id: r.metadata["path"] for r in accessed},
        points={r.sample_id: r.point_count for r in accessed},
        source="doi:10.5281/zenodo.6965147",
        travel_limit=0.08,
        units="MPa, dimensionless gamma",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--section", choices=("web", "flange", "plate"), default="flange")
    args = parser.parse_args()
    result = study(args.root, section=args.section)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result["selected"], result["stress_gate_passed"])
    raise SystemExit(0 if result["passed"] else 1)
