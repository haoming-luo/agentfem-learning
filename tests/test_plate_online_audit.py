"""Offline checks on the plate study; no Gmsh, trained weights or FE execution."""

import runpy
from pathlib import Path

import numpy as np
import pytest

audit = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "examples/structural_transfer/plate_online_audit.py"
    )
)


@pytest.mark.parametrize(
    "medium,fine,outcome",
    [
        (3.1, None, "below"),
        (3.8, None, "above"),
        (3.63, 3.54, "changed_side"),
        (3.70, 3.61, "unresolved"),
        (3.60, 3.60, "unresolved"),
        (3.70, 3.69, "above"),
    ],
)
def test_unresolved_mesh_never_becomes_a_side(medium, fine, outcome):
    calls = [{"h_m": 0.0175, "peak_Pa": medium * 1e6}]
    if fine is not None:
        calls.append({"h_m": 0.011, "peak_Pa": fine * 1e6})
    row = {"calls": calls, "resolution": outcome}
    assert audit["side"](row) == ("reference" if outcome in {"above", "below"} else "deferred")
    with pytest.raises(ValueError, match="conflict"):
        audit["side"]({**row, "resolution": "above" if outcome != "above" else "below"})
    if fine is not None:
        with pytest.raises(ValueError, match="Refinement"):
            audit["side"]({**row, "calls": calls[:1]})


def test_probe_order_and_component_layout_are_part_of_the_question():
    point = (0.2, 1.25)
    probes = audit["coords"](*point)
    values = {"vm": np.ones((1, 192)), "u": np.ones((2, 192))}
    row = {"status": "direct", "fields": values, "probes_m": probes, "predicted_Pa": 1.0}
    audit["fields"](row, point)
    with pytest.raises(AssertionError):
        audit["fields"]({**row, "probes_m": probes[:, ::-1]}, point)
    with pytest.raises(ValueError):
        audit["fields"]({**row, "fields": {**values, "u": values["u"].T}}, point)
    with pytest.raises(ValueError):
        audit["fields"]({**row, "status": "deferred"}, point)


def test_regional_stress_cannot_hide_in_an_acceptable_global_error():
    y = {"vm": np.ones((1, 192)), "u": np.ones((2, 192))}
    trial = {k: v.copy() for k, v in y.items()}
    trial["vm"][0, 112] += 0.09
    scores = audit["ratios"](y, trial)
    assert scores["vm_l2"] < 1 and scores["left_linf"] == 0
    assert scores["right_linf"] == pytest.approx(0.09 / 0.08)


def test_reject_changed_plan_before_any_data_access(tmp_path):
    (tmp_path / "plan.json").write_text('{"id": "incorrect"}')
    with pytest.raises(ValueError, match="Changed plan"):
        audit["audit"](tmp_path, tmp_path, "incorrect")
