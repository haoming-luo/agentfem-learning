# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Analytic boundaries and local mesh sensitivity without a solver."""

import importlib
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
from agentfem import learning

ROOT = Path(__file__).resolve().parents[1] / "examples" / "structural_transfer"


@pytest.fixture
def probes(monkeypatch):
    if (
        not hasattr(learning, "sampled_field_errors")
        or "reference_points" not in inspect.signature(learning.sampled_field_errors).parameters
    ):
        pytest.skip("Requires the paired core's registered probe check")
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.delitem(sys.modules, "registered_probes", raising=False)
    try:
        yield importlib.import_module("registered_probes")
    finally:
        sys.modules.pop("registered_probes", None)


def test_pressure_signs_and_open_end_boundary_conditions(probes):
    r = 0.75
    load = probes.LOAD
    hoop = load * np.array([1 + r * r, 2 * r * r]) / (1 - r * r)
    radial = np.array([-load, 0.0])
    x = np.array([[r, 0], [0, 1]])
    u, vm = probes.open_ends(x, 1 - r)
    np.testing.assert_allclose(vm, np.sqrt(hoop**2 - hoop * radial + radial**2))
    np.testing.assert_allclose(u, x * ((hoop - 0.3 * radial) / 210e9)[:, None])
    with pytest.raises(ValueError):
        probes.open_ends(np.array([[0.0, 0.0]]), 1 - r)


@pytest.mark.parametrize("size", [0.1743, 0.2587, 0.3129])
def test_pipe_control_rotations_preserve_magnitudes_not_vectors(probes, size):
    x, groups = probes.stations("pipe", size)
    assert len(x) == 481 and groups["bore_band"].sum() == 111
    exact = x, *probes.open_ends(x, size)
    result = probes.score("pipe", size, [exact] * 3)
    assert result["unresolved"] == []
    assert result["rotation_control_l2"] == pytest.approx(2**0.5)
    with pytest.raises(ValueError, match="probe coordinates"):
        probes.score("pipe", size, [exact, exact, (x[::-1], *exact[1:])])


def test_ring_error_cannot_hide_in_global_average(probes):
    x, groups = probes.stations("bracket", 0.2587)
    assert len(x) == 192 + 5 * 17 and np.all(np.sum(list(groups.values()), axis=0) == 1)
    assert not np.any((x > 0.2587).all(axis=1))
    u = x.copy()
    vm = np.ones(len(x))
    trial = vm.copy()
    trial[groups["r6mm"]] *= 1.015
    exact = x, u, vm
    details = probes.score("bracket", 0.2587, [exact, (x, u, trial), exact])
    assert details["scores"][-1]["all"]["within_limits"] is True
    assert details["unresolved"] == ["r6mm"]
    np.testing.assert_allclose(np.linalg.norm(x[groups["r6mm"]] - 0.2587, axis=1), 0.006)


def test_read_does_not_weaken_decisions_or_reinterpret_numbers(probes):
    import runpy

    matches = runpy.run_path(str(ROOT / "review_probes.py"))["_matches"]
    assert matches({"x": [1.2, True]}, {"x": [1.2 + 1.0e-14, True]})
    for bad in ([1.2, 1], [1.2, False], [1.2], [1.2 + 1.0e-9, True]):
        assert not matches({"x": [1.2, True]}, {"x": bad})


@pytest.fixture
def grading(probes, monkeypatch):
    for name in ("review_feature_mesh", "review_probes"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        yield importlib.import_module("review_feature_mesh")
    finally:
        for name in ("review_feature_mesh", "review_probes"):
            sys.modules.pop(name, None)


def _fixture(size, h, grading):
    cell = {
        "metric": "simplex_mean_ratio",
        "minimum_quality": 0.6,
        "area_m2": size * (4 - size),
        "cells": 200,
    }
    load = grading.LOAD * size
    return {
        "graded": cell.copy(),
        "uniform": cell.copy(),
        "graded_seconds_including_mesh": 3.5,
        "sizing": {
            "point_tags": [1, 2, 3],
            "kind": "gmsh_point_distance_threshold",
            "dimension": 2,
            **grading.requested_size(h),
        },
        "mechanics": {
            "strain_energy": 300.0,
            "external_work": 300.0,
            "energy_balance_error": 0.0,
            "relative_force_balance_error": 1.0e-11,
            "reaction_force_resultant": [0.0, load],
            "external_force_resultant": [0.0, -load],
        },
    }


@pytest.mark.parametrize(
    "corruption",
    [
        "mesh",
        "sign",
        "diagnostic",
        "point",
        "missing",
        "tag",
        "energy",
        "quality",
        "level",
        "work",
        "residual",
        "force",
    ],
)
def test_resolution_checks_require_mesh_and_mechanics(grading, corruption):
    size = grading.SIZES[0]
    x, _ = grading.stations("bracket", size)
    rows = [(x, x.copy(), np.ones(len(x))) for _ in grading.LEVELS]
    levels = [_fixture(size, h, grading) for h in grading.LEVELS]
    assert not grading.assess(size, rows, levels)["unresolved"]
    middle = levels[1]
    mechanics = middle["mechanics"]
    if corruption == "mesh":
        middle["graded"]["cells"] = grading.CELL_LIMIT + 1
    elif corruption == "sign":
        mechanics["reaction_force_resultant"][1] *= -1
    elif corruption == "diagnostic":
        mechanics["relative_force_balance_error"] = False
    elif corruption == "point":
        rows[-1] = (x[::-1], x.copy(), np.ones(len(x)))
    elif corruption == "missing":
        rows.pop()
    elif corruption == "tag":
        middle["sizing"]["point_tags"] = [1, 1, 2]
    elif corruption == "energy":
        mechanics["strain_energy"] = float("nan")
    elif corruption == "quality":
        middle["uniform"]["minimum_quality"] = 0.05
    elif corruption == "level":
        levels.reverse()
    elif corruption == "work":
        mechanics["external_work"] = 100.0
    elif corruption == "residual":
        mechanics["relative_force_balance_error"] = 2.0e-7
    elif corruption == "force":
        mechanics["external_force_resultant"][0] = 100.0
    with pytest.raises(ValueError):
        grading.assess(size, rows, levels)


def test_old_comparison_must_have_independent_pin(grading, tmp_path):
    from agentfem.results import SimulationResult

    wrong = SimulationResult("other").write_manifest(tmp_path / "result.json")
    with pytest.raises(ValueError, match="seal"):
        grading.baseline(wrong, "sha256:" + "0" * 64)
