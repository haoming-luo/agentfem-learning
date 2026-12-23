"""Independent analytical checks on the published calibration example."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
example = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "examples/learned_constitutive_denim/coupon_comparison.py"
    )
)


def test_spectrum_reduces_to_known_single_branch_laws(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "examples/learned_constitutive_denim"
    monkeypatch.syspath_prepend(str(folder))
    spectrum = runpy.run_path(str(folder / "spectrum_validation.py"))["response"]
    recovery = runpy.run_path(str(folder / "cyclic_transfer.py"))["recovery_history"]
    params = (201000.0, 320.0, 1500.0, 38000.0)
    strain = 0.013 * np.sin(np.linspace(0, 8 * np.pi, 480))
    strain = np.r_[0, 320 / 201000.0, -320 / 201000.0, strain]
    linear = example["stress_history"](strain, params)
    np.testing.assert_allclose(spectrum(strain, params, (0,)), linear, atol=1e-4, rtol=1e-10)
    for gamma in (0.1, 200.0, 1600.0):
        exact = recovery(strain, (*params, gamma))
        predicted = spectrum(strain, params, (gamma,))
        np.testing.assert_allclose(predicted, exact, atol=1e-4, rtol=1e-10)
        split = spectrum(strain, (*params[:3], 30000, 8000), (gamma, gamma))
        np.testing.assert_allclose(split, exact, atol=1e-4, rtol=1e-10)
    with pytest.raises(ValueError):
        spectrum(strain, params, (-1,))


def test_uniaxial_tension_reverse_yield_and_hardening():
    stress = example["stress_history"]
    strain = np.array([0, 0.001, 0.004, 0.003, 0, -0.003])
    actual = stress(strain, (200000, 400, 0, 0)) / 1e6
    np.testing.assert_allclose(actual, [0, 200, 400, 200, -400, -400])
    a = stress(strain, (200000, 400, 10000, 0))
    b = stress(strain, (200000, 400, 0, 10000))
    np.testing.assert_allclose(a[:4], b[:4])
    assert a[-1] < b[-1]


def test_collinear_fit_cannot_identify_two_independent_coefficients():
    info = example["fit_diagnostics"](
        SimpleNamespace(
            jac=np.array([[1, 1e9], [2, 2e9], [3, 3e9]]),
            active_mask=np.zeros(2),
            cost=0,
            nfev=1,
        )
    )
    assert info["rank"] == 1
    assert info["condition_number"] is None


@pytest.mark.parametrize("section", ["web", "flange", "plate"])
def test_protocol_split_keeps_test_files_closed(monkeypatch, section):
    folder = Path(__file__).resolve().parents[1] / "examples/learned_constitutive_denim"
    monkeypatch.syspath_prepend(str(folder))
    study = runpy.run_path(str(folder / "cyclic_transfer.py"))["study"]
    calls = []

    def load(root, **kwargs):
        calls.append(kwargs)
        return []

    def compare(rows, candidates, **kwargs):
        assert kwargs["tolerance"] == 0.05
        assert len(kwargs["validation"]) == (4 if section == "plate" else 2)
        assert [i.split("_")[0] for i in kwargs["held_out"]] == ["LP9", "LP10"]
        assert kwargs["fit"] + kwargs["validation"] == calls[0]["specimen_ids"]
        return {}

    monkeypatch.setitem(study.__globals__, "load_samples", load)
    monkeypatch.setitem(study.__globals__, "compare_histories", compare)
    result = study(None, section=section)
    assert len(calls) == 1
    assert calls[0]["series"] == result["series"]
    assert calls[0]["source"] == result["section"]


def test_cohort_plan_uses_index_and_quarantines_both_ends(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "examples/learned_constitutive_denim"
    monkeypatch.syspath_prepend(str(folder))
    cohort = runpy.run_path(str(folder / "cohort_audit.py"))
    rows = [
        {
            "source": name,
            "file": f"{name}/{i}.csv",
            "id": "",
            "lp": f"LP{lp}",
            "hidden_index": f"{name}-{i}",
        }
        for name in ("A", "B", "C")
        for i, lp in enumerate((1, 2, 4, 7, 9, 10, 9))
    ]
    plan = cohort["cohorts"](rows)
    assert plan[0]["split"]["held_out"] == ["A-4", "A-6", "A-5"]
    index = {row["hidden_index"]: row["file"] for row in rows}
    keys = dict(zip(index.values(), range(len(rows)), strict=True))
    keys["B/4.csv"] = keys["A/1.csv"]
    flagged, collisions = cohort["quarantine"](plan, index, keys)
    assert flagged == {0, 1}
    assert collisions == [[(0, "fit", "A-1"), (1, "held_out", "B-4")]]
    with pytest.raises(ValueError, match="Ambiguous"):
        cohort["cohorts"]([*rows, rows[0]])


def test_protocol_screen_never_guesses_or_relabels(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "examples/learned_constitutive_denim"
    monkeypatch.syspath_prepend(str(folder))
    screen = runpy.run_path(str(folder / "cohort_audit.py"))["protocol_conflicts"]
    rows = [
        {"lp": "LP1", "file": "x/LP3_S1.csv", "id": "LP3_S1", "hidden_index": "45"},
        {"lp": "LP9", "file": "x/LP2_S1.csv", "id": "", "hidden_index": "90"},
        {"lp": "LP10", "file": "x/LP10_S2.csv", "id": "LP10_a", "hidden_index": "91"},
        {"lp": "LP1", "file": "x/unknown.csv", "id": "experiment", "hidden_index": "92"},
    ]
    assert screen(rows) == {
        "45": {"declared": "LP1", "specimen": "LP3", "filename": "LP3"},
        "90": {"declared": "LP9", "filename": "LP2"},
    }
    assert rows[0]["lp"] == "LP1"


def test_protocol_extension_requires_frozen_pass_and_new_specimens(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "examples/learned_constitutive_denim"
    monkeypatch.syspath_prepend(str(folder))
    plan = runpy.run_path(str(folder / "frozen_protocols.py"))["planned_reference"]
    cohort = {"source": "plate", "folder": "data/plate", "passed": True, "selected": "linear"}
    report = {
        "section": "plate",
        "series": "plate",
        "stress_gate_passed": True,
        "passed": True,
        "selected": "linear",
        "coordinate": "sample_index",
        "travel_limit": 0.08,
        "tolerance": 0.05,
        "sources": {"1": "old"},
    }
    rows = [
        {
            "source": "plate",
            "file": f"data/plate/{k}",
            "id": k,
            "hidden_index": k,
            "lp": "LP" + k,
        }
        for k in ("1", "5", "6", "8")
    ]
    assert plan(rows, cohort, report) == rows[1:]
    with pytest.raises(ValueError, match="Incomplete"):
        plan(rows, cohort, report, protocols=("LP3", "LP5", "LP6", "LP8"))
    with pytest.raises(ValueError, match="Conflicting"):
        plan([{**rows[0], "id": "LP3_S1_plate"}, *rows[1:]], cohort, report)
    with pytest.raises(ValueError, match="Conflicting"):
        plan([*rows[:-1], {**rows[-1], "file": "data/plate/LP1_S2.csv"}], cohort, report)
    with pytest.raises(ValueError, match="Incomplete"):
        plan(rows[:-1], cohort, report)
    with pytest.raises(ValueError, match="matching"):
        plan(rows, cohort, {**report, "tolerance": 0.06})
    rows[-1]["id"] = "1"
    with pytest.raises(ValueError, match="previously"):
        plan(rows, cohort, report)


def test_nonlinear_recovery_limit_and_consistency(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "examples/learned_constitutive_denim"
    monkeypatch.syspath_prepend(str(folder))
    recovery = runpy.run_path(str(folder / "cyclic_transfer.py"))["recovery_history"]
    params = (200000, 360, 800, 12000)
    strain = np.array([0, 0.01, -0.01, 0.003, 0.014])
    np.testing.assert_allclose(
        recovery(strain, (*params, 0)), example["stress_history"](strain, params)
    )
    for gamma in (100, 2000):
        stresses = recovery(strain, (*params, gamma)) / 1e6
        plastic = strain - stresses / params[0]
        backstress = accumulated = 0.0
        for delta, stress in zip(np.diff(plastic), stresses[1:], strict=True):
            accumulated += abs(delta)
            backstress = (backstress + params[3] * delta) / (1 + gamma * abs(delta))
            assert abs(stress - backstress) == pytest.approx(
                params[1] + params[2] * accumulated
            )
