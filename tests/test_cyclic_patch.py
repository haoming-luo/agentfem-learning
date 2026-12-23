"""The archived observations must reproduce the claims, without FE or model execution."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentfem_learning.learned_constitutive import uniaxial_cycle_metrics

example = Path(__file__).resolve().parents[1] / "examples/learned_constitutive_denim"
p = SimpleNamespace(**runpy.run_path(str(example / "cyclic_patch/protocol.py")))


def history(x):
    return {
        "strain": x.tolist(),
        "stress_pa": p.scalar_return(x).tolist(),
        "peeq": np.linspace(0, 0.01, len(x)).tolist(),
        "in_domain": True,
        "maximum_free_stress_pa": [0.0] * len(x),
    }


@pytest.fixture
def observed():
    points = {law: history(p.stations()) for law in p.LAWS}
    structure = {}
    for law, row in points.items():
        force = row["stress_pa"][1:]
        variable = "peeq" if law == "learned" else "equivalent_plastic_strain"
        structure[law] = {
            "right_n": force,
            "left_n": (-np.array(force)).tolist(),
            "resumed_n": force[4:],
            "state_scaled_max": {"displacement": 0, "plastic_strain": 0, variable: 0},
        }
    return {
        "policy": p.POLICY,
        "parameters": p.PARAMETERS,
        "hardening_pa": p.HARDENING,
        "points": points,
        "structure": structure,
        "tangent_relative_error": [1e-13] * 3,
        "ood": "AFM-MATERIAL-OUT-OF-DOMAIN",
    }


@pytest.mark.parametrize("key", ["left_n", "right_n", "resumed_n", "tangent", "state"])
def test_middle_station_and_restart_are_not_averaged(observed, key):
    assert p.checks(observed).acceptable
    row = observed["structure"]["learned"]
    if key == "state":
        row["state_scaled_max"]["peeq"] = 1.01
    elif key == "tangent":
        observed["tangent_relative_error"][1] = 0.001
    else:
        row[key][3] += 101.0
    assert not p.checks(observed).acceptable


@pytest.mark.parametrize(
    "key,value",
    [
        ("strain", 0.2),
        ("peeq", -0.01),
        ("maximum_free_stress_pa", 11),
        ("stress_pa", np.nan),
    ],
)
def test_invalid_observation_is_not_admissible(observed, key, value):
    observed["points"]["learned"][key][3] = value
    with pytest.raises(ValueError):
        p.checks(observed)


@pytest.mark.parametrize(
    "key", ["boundaries", "signed_work_j_per_m3", "drift_from_first_closure_pa"]
)
def test_cycles_recomputed_from_raw_ordered_trace(key):
    paths = {}
    for law in p.LAWS:
        for d in (3, 6):
            x = p.cyclic(d)
            row = history(x)
            row["cycles"] = uniaxial_cycle_metrics(
                x, row["stress_pa"], boundaries=range(0, len(x), 4 * d)
            )
            paths[f"{law}_{d}"] = row
    assert (
        p.cycle_comparisons(paths)["j2_6_vs_learned_6"]["maximum_common_stress_difference_pa"]
        == 0
    )
    paths["learned_6"]["cycles"][key][2] += 1
    with pytest.raises(ValueError, match="Cycle"):
        p.cycle_comparisons(paths)
