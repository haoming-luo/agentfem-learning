"""Boundary quadrature has its own tests, independent of optimizer behavior."""

import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
from agentfem import fracture

from agentfem_learning.neural_fields import xdem


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (0.75, None, (0.75, 1.0)),
        (None, 0.75, (1.0, 0.75)),
        (0.5, 0.75, (0.5, 0.75)),
        (None, None, (1.0, 1.0)),
    ],
)
def test_two_slit_cli_changes_only_the_named_side(plate, left, right, expected):
    script = Path(__file__).resolve().parents[1] / "examples/finite_domain_benchmarks/case.py"
    sizes = runpy.run_path(str(script))["_pair_sizes"](left, right)
    problem = xdem.two_collinear_cracks_domain_problem(plate.material, **sizes)
    assert tuple(c.length / 2 for c in problem.cracks.cracks) == expected


@pytest.fixture
def plate():
    law = fracture.linear_elastic_fracture_material(
        young_modulus=1000.0, poisson_ratio=0.3, assumption="plane_strain"
    )
    return xdem.two_collinear_cracks_domain_problem(
        law, half_width=6.0, half_height=4.0, remote_stress=2.0
    )


def test_exact_paired_tractions_and_known_edge_moment(plate):
    def stress(x):
        tensor = np.zeros((len(x), 2, 2))
        tensor[:, 1, 1] = 2.0
        return tensor

    field = SimpleNamespace(stress=stress)
    result = xdem.traction_balance(plate, field)
    assert result["edges"]["top"]["force"] == pytest.approx([0, 24])
    assert result["worst_relative_rms"] == 0.0
    assert result["relative_net_force"] < 1e-14
    assert result["relative_net_moment"] < 1e-14

    def asymmetric(x):
        s = stress(x)
        s[:, 1, 1] += x[:, 0] * (x[:, 1] + 4) / 8
        return s

    # Same opposing resultants, but ∫x²dx on the upper edge = 144.
    bent = xdem.traction_balance(plate, SimpleNamespace(stress=asymmetric), order=3)
    assert bent["relative_net_force"] < 1.0e-14
    assert bent["net_moment"] == pytest.approx(144.0)
    assert bent["relative_net_moment"] == pytest.approx(0.5)
    assert bent["worst_relative_rms"] == pytest.approx(np.sqrt(3))


def test_unbalanced_prescribed_load_is_separate_from_predicted_force(plate):
    changed = replace(plate, conditions=plate.conditions[1:])
    field = SimpleNamespace(stress=lambda x: np.zeros((len(x), 2, 2)))
    result = xdem.traction_balance(changed, field)
    assert result["relative_net_force"] == 0.0
    assert result["relative_prescribed_force"] == pytest.approx(1.0)
    assert result["worst_relative_rms"] == pytest.approx(1.0)
    clamped = replace(plate, conditions=(xdem.displacement_bc("base", "bottom", (0.0, 0.0)),))
    with pytest.raises(ValueError, match="reactions"):
        xdem.traction_balance(clamped, field)


@pytest.mark.parametrize("data", [np.nan, 1j, "1"])
def test_nonphysical_stress_cannot_mask_balance(plate, data):
    field = SimpleNamespace(stress=lambda x: np.full((len(x), 2, 2), data))
    with pytest.raises(ValueError, match="stress"):
        xdem.traction_balance(plate, field)
    with pytest.raises(ValueError, match="order"):
        xdem.traction_balance(plate, field, order=True)
