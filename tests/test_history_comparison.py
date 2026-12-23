import numpy as np
import pytest

from agentfem_learning.learned_constitutive import (
    ExperimentalUniaxialHistory,
    compare_histories,
)


def test_freeze_material_recipes_before_opening_a_specimen():
    import json
    from dataclasses import replace

    rows = [
        ExperimentalUniaxialHistory(
            str(i), [0, 1], [0, i], [0, 2 * i], "fixture", str(i) * 64, "test"
        )
        for i in (1, 2, 3)
    ]
    opened = []
    options = {
        "histories": rows[:2],
        "fit": ["1"],
        "validation": ["2"],
        "held_out": ["3"],
        "candidates": {"fit": lambda rows: lambda t, e: e * 2},
        "candidate_ids": {"fit": "slope-v1"},
        "tolerance": 0.05,
    }
    plan = json.loads(json.dumps(compare_histories(**options, validation_only=True)))
    assert plan["selected"] == "fit" and not plan["held_out_loaded"] and not plan["passed"]
    assert "3" not in plan["sources"] and "held_out_id" not in plan
    replay = {
        **options,
        "expected_selection": plan["selection_id"],
        "load_held_out": lambda ids: opened.append(ids) or rows[2:],
    }
    for change in (
        {"histories": [replace(rows[0], source_sha256="a" * 64), rows[1]]},
        {"candidate_ids": {"fit": "slope-v2"}},
        {"held_out": ["other"]},
        {"tolerance": 0.1},
        {"limits": {"stress_mae_pa": 1}},
    ):
        with pytest.raises(ValueError, match="Frozen selection mismatch"):
            compare_histories(**{**replay, **change})
    assert not opened
    final = compare_histories(**replay)
    assert final["selection_id"] == plan["selection_id"]
    assert final["passed"] and final["held_out_id"] and opened == [("3",)]
    for change in (
        {"validation_only": True},
        {"candidate_ids": {}},
        {"tolerance": True},
        {"limits": {"stress_mae_pa": False}},
        {"load_held_out": None},
    ):
        with pytest.raises(ValueError):
            compare_histories(**{**replay, **change})
    assert opened == [("3",)]


@pytest.mark.parametrize("reserved", [["1 "], [None], [False], [3], [" "], [""]])
def test_invalid_test_ids_do_not_reach_a_loader(reserved):
    rows = [
        ExperimentalUniaxialHistory(
            str(i), [0, 1], [0, i], [0, 2 * i], "fixture", str(i) * 64, "test"
        )
        for i in (1, 2)
    ]
    with pytest.raises(ValueError, match="sample IDs"):
        compare_histories(
            rows,
            {"candidate": lambda _: pytest.fail("invalid plan fitted")},
            fit=["1"],
            validation=["2"],
            held_out=reserved,
            load_held_out=lambda ids: pytest.fail("invalid plan loaded"),
            tolerance=0.01,
        )


@pytest.mark.parametrize(
    "bad",
    [
        np.array([0, 2 + 1j]),
        np.array([False, True]),
        np.ma.array([0.0, 2.0], mask=[False, True]),
    ],
)
def test_history_comparison_does_not_strip_masks_or_complex_components(bad):
    with pytest.raises(ValueError, match="real numerical"):
        ExperimentalUniaxialHistory("a", [0, 1], [0, 1], bad, "x", "a" * 64, "test")
    rows = [
        ExperimentalUniaxialHistory(
            str(i), [0, 1], [0, i], [0, 2 * i], "fixture", str(i) * 64, "test"
        )
        for i in (1, 2, 3)
    ]
    with pytest.raises(ValueError, match="real numerical"):
        compare_histories(
            rows,
            {"candidate": lambda _: lambda t, e: bad},
            fit=["1"],
            validation=["2"],
            held_out=["3"],
            tolerance=0.01,
        )


def test_holdout_is_used_once_after_selection():
    seen = []
    rows = [
        ExperimentalUniaxialHistory(
            str(i), [0, 1], [0, i], [0, 2 * i], "fixture", str(i) * 64, "test"
        )
        for i in (1, 2, 3)
    ]

    def fit(rows):
        assert [r.sample_id for r in rows] == ["1"]
        slope = np.linalg.lstsq(rows[0].strain[:, None], rows[0].stress, rcond=None)[0][0]
        return lambda t, strain: slope * strain

    def baseline(rows):
        def predict(t, strain):
            seen.append(strain[-1])
            return strain

        return predict

    options = {"fit": ["1"], "validation": ["2"], "held_out": ["3"], "tolerance": 0.01}
    result = compare_histories(rows, {"linear": fit, "baseline": baseline}, **options)
    assert result["selected"] == "linear" and result["stress_gate_passed"]
    assert seen == [2]
    rejected = compare_histories(rows, {"baseline": baseline}, **options)
    assert rejected["selected"] is None and rejected["held_out"] is None
    assert not rejected["stress_gate_passed"] and seen == [2, 2]
    from dataclasses import replace

    rows[-1] = replace(rows[-1], source_sha256=rows[0].source_sha256)
    with pytest.raises(ValueError, match="crosses partitions"):
        compare_histories(rows, {"linear": fit}, **options)


def test_sealed_test_samples_are_loaded_only_for_a_frozen_winner():
    from dataclasses import replace

    rows = [
        ExperimentalUniaxialHistory(
            str(i), [0, 1], [0, i], [0, 2 * i], "fixture", str(i) * 64, "test"
        )
        for i in (1, 2, 3)
    ]
    opened = []

    def load(ids):
        opened.append(ids)
        return rows[2:]

    def compare(loader, scale=2, available=rows[:2]):
        return compare_histories(
            available,
            {"candidate": lambda training: lambda t, e: scale * e},
            fit=["1"],
            validation=["2"],
            held_out=["3"],
            tolerance=0.01,
            load_held_out=loader,
        )

    rejected = compare(load, scale=1)
    assert opened == [] and not rejected["held_out_loaded"]
    assert set(rejected["sources"]) == {"1", "2"}
    passed = compare(load)
    assert opened == [("3",)] and passed["stress_gate_passed"]
    assert passed["held_out_loaded"] and set(passed["sources"]) == {"1", "2", "3"}
    with pytest.raises(ValueError, match="unopened"):
        compare(load, available=rows)
    for wrong in ([], [rows[1]], [rows[2]] * 2):
        with pytest.raises(ValueError, match="Deferred sample IDs"):
            compare(lambda ids, wrong=wrong: wrong)
    with pytest.raises(ValueError, match="crosses partitions"):
        compare(lambda ids: [replace(rows[2], source_sha256=rows[0].source_sha256)])


def test_work_and_peak_limits_are_enforced_before_opening_test_and_after_selection():
    rows = [
        ExperimentalUniaxialHistory(
            str(i), [0, 1], [0, i], [0, 2 * i], "fixture", str(i) * 64, "test"
        )
        for i in (1, 2, 3)
    ]
    opened = []

    def loader(ids):
        opened.append(ids)
        return rows[2:]

    def compare(limits):
        return compare_histories(
            rows[:2],
            {"a": lambda training: lambda t, e: e * 2.1},
            fit=["1"],
            validation=["2"],
            held_out=["3"],
            tolerance=0.1,
            limits=limits,
            load_held_out=loader,
        )

    for invalid in ({"unknown": 1}, {"signed_work_relative_error": np.nan}):
        with pytest.raises(ValueError, match="known error limits"):
            compare(invalid)
    assert not compare({"maximum_absolute_stress_error_pa": 0.19})["passed"]
    assert not compare({"signed_work_relative_error": 0.04})["passed"]
    assert not opened
    report = compare({"absolute_work_error_j_per_m3": 0.3})
    assert report["held_out"]["violations"] == {"absolute_work_error_j_per_m3": ["3"]}
    assert report["stress_gate_passed"] and not report["passed"]
    assert opened == [("3",)]


def test_repackaged_history_rejected_even_with_new_ids_and_source_hash():
    rows = [
        ExperimentalUniaxialHistory(
            str(i), [0, 1], [-0.0 if i == 2 else 0.0, 1], [0, 2], "fixture", str(i) * 64, "test"
        )
        for i in (1, 2, 3)
    ]
    assert rows[0].sample_fingerprint == rows[1].sample_fingerprint
    with pytest.raises(ValueError, match="crosses partitions"):
        compare_histories(
            rows,
            {"a": lambda training: None},
            fit=["1"],
            validation=["2"],
            held_out=["3"],
            tolerance=0.1,
        )


def test_material_refusal_cannot_drop_a_difficult_sample_or_reselect():
    from agentfem.constitutive import MaterialApplicabilityError

    rows = [
        ExperimentalUniaxialHistory(
            str(i), [0, 1], [0, i], [0, 2 * i], "fixture", str(i) * 64, "test"
        )
        for i in (1, 2, 3)
    ]
    options = {"fit": ["1"], "validation": ["2"], "held_out": ["3"], "tolerance": 0.1}

    def candidate(limit, status="out_of_domain"):
        def predict(time, strain):
            if strain[-1] > limit:
                raise MaterialApplicabilityError(status, "unsupported strain")
            return strain * 2

        return lambda training: predict

    models = {"a": candidate(2), "b": candidate(3), "c": candidate(1)}
    report = compare_histories(rows, models, **options)
    assert report["validation"]["c"]["failure"]["sample_id"] == "2"
    assert report["selected"] == "a" and not report["stress_gate_passed"]
    assert report["held_out"]["failure"]["sample_id"] == "3"
    with pytest.raises(MaterialApplicabilityError, match="INVALID-STATE"):
        compare_histories(rows, {"invalid": candidate(1, "invalid_state")}, **options)
