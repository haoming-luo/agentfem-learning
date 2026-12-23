"""Validation-only stress/work comparison with fixed recovery spectra.

A separate uniaxial experiment, never a refit on the old LP9/10 labels.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem.provenance import content_fingerprint
from coupon_comparison import fit_diagnostics, load_samples
from scipy.optimize import brentq, least_squares

from agentfem_learning.learned_constitutive import compare_histories

# Fixed inverse-strain scales, not learned per specimen. Includes a reduction
# to linear combined hardening, for a direct check of the shared integrator.
CANDIDATES = {
    "linear": (0.0,),
    "short": (200.0,),
    "two_scale": (50.0, 500.0),
    "three_scale": (25.0, 200.0, 1600.0),
}


def response(strain, parameters, rates):
    """Uniaxial backward Euler, isotropic slope H, parallel dynamic recovery."""
    young, initial, slope, *moduli = parameters
    if (
        not rates
        or len(moduli) != len(rates)
        or min(young, initial) <= 0
        or min(slope, *moduli, *rates) < 0
        or not np.isfinite([*parameters, *rates]).all()
    ):
        raise ValueError("Require positive E and Y and nonnegative hardening and rates.")
    stress = []
    plastic = accumulated = 0.0
    back = [0.0] * len(rates)
    for total in strain:
        trial = young * (total - plastic)
        relative = trial - sum(back)
        excess = abs(relative) - initial - slope * accumulated
        if excess > 0:
            direction = 1.0 if relative > 0 else -1.0
            coefficients = [
                c - g * direction * x for c, g, x in zip(moduli, rates, back, strict=True)
            ]

            # Invariant |g*x| <= c makes this scalar residual strictly decreasing.
            def consistency(d, excess=excess, coefficients=coefficients):
                return (
                    excess
                    - (young + slope) * d
                    - sum(a * d / (1 + g * d) for a, g in zip(coefficients, rates, strict=True))
                )

            step = brentq(consistency, 0, 2 * excess / young, xtol=1e-16)
            back = [
                (x + c * direction * step) / (1 + g * step)
                for x, c, g in zip(back, moduli, rates, strict=True)
            ]
            plastic += direction * step
            accumulated += step
            residual = (
                abs(young * (total - plastic) - sum(back)) - initial - slope * accumulated
            )
            if abs(residual) > 1e-7:
                raise ArithmeticError("Plastic update failed consistency in MPa.")
        stress.append(young * (total - plastic))
    return 1e6 * np.asarray(stress)


def factory(rates, fitted, key):
    def fit(rows):
        def residual(x):
            return np.concatenate(
                [
                    (response(row.strain, x, rates) - row.stress)
                    / (1e6 * np.sqrt(row.point_count))
                    for row in rows
                ]
            )

        count = len(rates)
        solution = least_squares(
            residual,
            [200000, 380, 1000, *([10000 / count] * count)],
            bounds=(
                [120000, 100, 0, *([0] * count)],
                [260000, 900, 30000, *([150000] * count)],
            ),
            x_scale="jac",
        )
        if not solution.success:
            raise ArithmeticError(solution.message)
        fitted[key] = {
            **fit_diagnostics(solution),
            "parameter_order": ["E", "Y", "H", *[f"C_{i}" for i in range(count)]],
            "parameters_mpa": solution.x.tolist(),
            "rates": list(rates),
        }
        return lambda t, strain: response(strain, solution.x, rates)

    return fit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)


def run(data, audit, output):
    entries = json.loads((audit / "summary.json").read_bytes())
    groups = json.loads((audit / "plan.json").read_bytes())
    if len(groups) != 25 or sum(e["status"] == "evaluated" for e in entries) != 20:
        raise ValueError("Require the conflict-screened 25-cohort reference.")
    recipe = {
        "source": digest(Path(__file__)),
        "loader": digest(Path(__file__).with_name("coupon_comparison.py")),
        "archive_plan": digest(audit / "plan.json"),
        "prior_screen": digest(audit / "summary.json"),
        "rates": CANDIDATES,
        "coordinate": "sample_index",
        "travel_limit": 0.08,
        "tolerance": 0.05,
        "limits": {"signed_work_relative_error": 0.05},
        "scope": "Retrospective validation only. Never access LP9/10.",
    }
    output.mkdir()
    save(output / "plan.json", recipe)
    results = []
    for i, (entry, group) in enumerate(zip(entries, groups, strict=True)):
        if entry["source"] != group["source"] or entry["folder"] != group["folder"]:
            raise ValueError("Cohort identity changed")
        if entry["status"] == "quarantined":
            continue
        selection = json.loads((audit / entry["selection_file"]).read_bytes())
        split = group["split"]
        if (
            not selection["validation_only"]
            or selection["held_out_loaded"]
            or selection["partitions"] != split
            or entry["selection_id"] != selection["selection_id"]
        ):
            raise ValueError("Expected the original validation-only split.")
        rows = load_samples(
            data,
            specimen_ids=split["fit"] + split["validation"],
            travel_limit=recipe["travel_limit"],
            source=entry["source"],
            series=Path(entry["folder"]).name,
            use_index=True,
            coordinate=recipe["coordinate"],
        )
        if {r.sample_id: r.sample_fingerprint for r in rows} != selection[
            "sample_fingerprints"
        ]:
            raise ValueError("Development samples differ from the frozen histories")
        fits = {}
        result = compare_histories(
            rows,
            {k: factory(rates, fits, k) for k, rates in CANDIDATES.items()},
            **split,
            validation_only=True,
            tolerance=recipe["tolerance"],
            limits=recipe["limits"],
            candidate_ids={k: content_fingerprint([recipe, k]) for k in CANDIDATES},
        )
        if result["held_out_loaded"] or result["passed"]:
            raise ValueError("Not a blind evaluation")
        path = output / f"validation-{i:02}.json"
        save(path, {**result, "fits": fits})
        row = {
            "file": path.name,
            "sha256": digest(path),
            "source": entry["source"],
            "folder": entry["folder"],
            "selected": result["selected"],
            "scores": {
                k: {
                    "stress": v["worst_nrmse"],
                    "work": max(m["signed_work_relative_error"] for m in v["samples"].values()),
                }
                for k, v in result["validation"].items()
            },
        }
        print(path.name, row["selected"], flush=True)
        results.append(row)
    save(output / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "audit", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
