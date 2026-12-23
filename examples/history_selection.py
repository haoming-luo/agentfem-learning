"""Select an elastic law, freeze the comparison, then evaluate one synthetic coupon.

Run with Python and NumPy; no model download, training framework or FEM solve.
These generated records demonstrate data separation, not material calibration.
"""

import hashlib
import json

import numpy as np

from agentfem_learning.learned_constitutive import (
    ExperimentalUniaxialHistory,
    compare_histories,
)


def specimen(name, amplitude, modulus_pa):
    time = np.linspace(0, 1, 21)
    strain = time * amplitude
    stress = modulus_pa * strain
    data = np.column_stack((time, strain, stress)).astype("<f8")
    return ExperimentalUniaxialHistory(
        sample_id=name,
        coordinate=time,
        strain=strain,
        stress=stress,
        source_identifier="synthetic:elastic-ramp",
        source_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
        license="synthetic fixture",
    )


def elastic(training):
    strain = np.concatenate([row.strain for row in training])
    stress = np.concatenate([row.stress for row in training])
    young = (strain @ stress) / (strain @ strain)
    return lambda time, e: young * e


def compare():
    development = [specimen("A", 0.001, 204e9), specimen("B", 0.0008, 201e9)]
    options = {
        "histories": development,
        "candidates": {"fitted": elastic, "nominal": lambda rows: lambda t, e: 190e9 * e},
        "candidate_ids": {"fitted": "least-squares-zero-intercept-v1", "nominal": "190-GPa-v1"},
        "fit": ["A"],
        "validation": ["B"],
        "held_out": ["C"],
        "tolerance": 0.05,
        "limits": {"maximum_absolute_stress_error_pa": 10e6},
    }
    plan = compare_histories(**options, validation_only=True)
    # A real campaign archives this JSON separately before collecting specimen C.
    saved = json.loads(json.dumps(plan, allow_nan=False))

    def load(ids):
        if ids != ("C",):
            raise ValueError("Unexpected specimen.")
        return [specimen("C", 0.0009, 198e9)]

    return compare_histories(
        **options, expected_selection=saved["selection_id"], load_held_out=load
    )


if __name__ == "__main__":
    result = compare()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
