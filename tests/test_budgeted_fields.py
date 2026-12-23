"""The budget challenge reviewer works without a mesh generator or FE runtime."""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from agentfem import learning


@pytest.fixture
def example(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "examples/budgeted_fields"
    monkeypatch.syspath_prepend(str(path))
    for name in (
        "acquire",
        "review",
        "design",
        "coupon",
        "fidelity",
        "fidelity_trial",
        "admission",
    ):
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    return importlib.import_module("review")


def test_registered_fields_and_disjoint_splits(example):
    from coupon import SPACE, holes, probes
    from design import check_split

    assert len(check_split()) == 232
    cases = example.holdout()
    assert len(cases) == 40
    for j, p in enumerate(cases):
        assert p["aspect"] == (1 if j < 20 else 0.72)
        xy = probes(p).reshape(2, 4, 24, 2)
        for (x, a), block in zip(holes(p), xy, strict=True):
            delta = block - [x, 0.5]
            radial = np.linalg.norm(delta, axis=-1)
            assert np.allclose(radial[-1], 0.46)
            assert np.allclose(radial[0, 0], a + 0.018)
            assert np.allclose(radial[0, 6], a * p["aspect"] + 0.018)
            assert np.all(np.diff(radial, axis=0) > 0)
            assert np.min(np.linalg.norm(delta / [a, a * p["aspect"]], axis=-1)) > 1
    with pytest.raises(ValueError):
        probes({**cases[0], "aspect": 0.8})
    with pytest.raises(ValueError):
        SPACE.validate({**cases[0], "third": 0.1})


def test_small_global_error_does_not_hide_a_hotspot(example):
    ref = {"u": np.ones((2, 2, 192)), "vm": np.ones((2, 1, 192))}
    estimate = {k: v.copy() for k, v in ref.items()}
    estimate["vm"][0, 0, 97] += 0.09
    if not callable(getattr(learning, "sampled_field_errors", None)):
        assert os.getenv("AGENTFEM_REQUIRE_FIELD_KIT") != "1", "Missing paired field scorer"
        with pytest.raises(RuntimeError, match="learning.sampled_field_errors"):
            example.evaluate(ref, estimate)
        return
    result = example.evaluate(ref, estimate)
    assert result["passed"] == 1
    assert result["worst"] == pytest.approx(1.125)
    assert result["cases"][0]["vm"]["all"]["worst_l2"] < 0.01
    assert result["cases"][0]["vm"]["right_inner"]["worst_linf"] == pytest.approx(0.09)
    with pytest.raises(ValueError, match="rows"):
        example.evaluate(ref, {"vm": estimate["vm"][:1], "u": estimate["u"]})
    with pytest.raises(ValueError):
        example.evaluate(ref, {"vm": estimate["vm"], "u": np.full((2, 2, 192), np.nan)})


@pytest.mark.parametrize("missing", ["sampled_field_errors", "input_manifest", "read_records"])
def test_incomplete_core_stops_before_writing_or_solving(
    example, monkeypatch, tmp_path, missing
):
    import acquire
    import fidelity_trial
    from agentfem import campaigns

    def unsupported(*args, **kwargs):
        pytest.fail("Launched or wrote before checking the installed API")

    # Capability probes, not fake scientific results. Remove just one capability.
    monkeypatch.setattr(campaigns, "read_records", unsupported, raising=False)
    monkeypatch.setattr(campaigns.Campaign, "input_manifest", unsupported, raising=False)
    monkeypatch.setattr(
        learning,
        "sampled_field_errors",
        lambda a, b, *, regions=None: unsupported(),
        raising=False,
    )
    monkeypatch.setattr(campaigns.Campaign, "run", unsupported)
    for module in (acquire, fidelity_trial):
        monkeypatch.setattr(module, "save", unsupported)
    owner = {
        "sampled_field_errors": learning,
        "input_manifest": campaigns.Campaign,
        "read_records": campaigns,
    }
    monkeypatch.setattr(owner[missing], missing, None)
    target = tmp_path / "empty"
    with pytest.raises(RuntimeError, match=missing):
        acquire.benchmark(target)
    with pytest.raises(RuntimeError, match=missing):
        fidelity_trial.run(target, "train", None)
    assert not target.exists()


def test_region_capability_is_required(example, monkeypatch):
    monkeypatch.setattr(learning, "sampled_field_errors", lambda a, b: {}, raising=False)
    ref = {"u": np.ones((1, 2, 192)), "vm": np.ones((1, 1, 192))}
    with pytest.raises(RuntimeError, match="regions"):
        example.evaluate(ref, ref)


def test_empty_group_is_not_a_zero_error_result(example):
    ref = {"u": np.ones((0, 2, 192)), "vm": np.ones((0, 1, 192))}
    with pytest.raises(ValueError, match="non-empty field rows"):
        example.evaluate(ref, ref)


def test_wins_require_median_worst_and_counts(example):
    baseline = {"passed": 7, "total": 10, "median": 0.8, "worst": 1.9}
    improved = {**baseline, "median": 0.75}
    assert example.beats(baseline, improved)
    for change in ({"total": 9}, {"passed": 6}, {"median": 0.8}, {"worst": 1.91}):
        assert not example.beats(baseline, {**improved, **change})


def test_wrong_prediction_pin_stops_before_reference_work(example, tmp_path):
    (tmp_path / "predictions.json").write_text("{}")
    with pytest.raises(ValueError, match="independent pin"):
        example.review(tmp_path, "wrong", True)
    assert not (tmp_path / "test").exists()


def test_budget_comparison_and_fresh_groups(example):
    from fidelity import SCHEDULE, charge, design_rows

    train, test = design_rows()
    assert len(train) == 3
    assert len(test) == 40
    assert not any(case in test for case in example.holdout())
    for arm in SCHEDULE:
        costs = charge(arm, [6.0] * 24, [1.0] * 48, [1.0] * 40)
        assert costs["credits"] == (40 if arm == "raw" else 144)
        assert costs["total_fem_s"] == costs["credits"]
        assert costs["request_fem_s"] == (40 if arm in ("online", "raw") else 0)
    with pytest.raises(ValueError, match="Incomplete"):
        charge("online", [1.0] * 24, [1.0] * 48, [1.0] * 39)
    with pytest.raises(ValueError, match="charges"):
        charge("online", [1.0] * 24, [1.0] * 48, [0.0] * 40)


def test_no_query_without_authorized_predecessor(example, tmp_path):
    from fidelity_trial import run

    for stage, previous in (("query", "train"), ("review", "query"), ("replay", "review")):
        (tmp_path / (previous + ".json")).write_text("{}")
        with pytest.raises(ValueError, match="previous"):
            run(tmp_path, stage, "wrong")
    assert not (tmp_path / "requests").exists()
    assert not (tmp_path / "test").exists()


def test_changed_forecast_or_zero_cost_stops_replay(example, tmp_path):
    from fidelity_trial import evidence, snapshot

    path = tmp_path / "fields.npz"
    snapshot(path, {"x": np.ones(4)}, True)
    with pytest.raises(ValueError, match="prediction changed"):
        snapshot(path, {"x": np.zeros(4)}, False)
    proof = tmp_path / "trial.json"
    evidence(proof, {"seconds": {"fit": 0.0}, "x": 2}, write=True)
    with pytest.raises(ValueError, match="Replay"):
        evidence(proof, {"seconds": {"fit": 1.0}, "x": 2}, write=False)


def test_synthetic_replay_without_fem(example, tmp_path, monkeypatch):
    import coupon
    from agentfem import campaigns, datasets
    from design import parameters, probes
    from fidelity_trial import digest, run

    if not all(
        callable(api)
        for api in (
            getattr(learning, "sampled_field_errors", None),
            getattr(campaigns.Campaign, "input_manifest", None),
            getattr(campaigns, "read_records", None),
        )
    ):
        assert os.getenv("AGENTFEM_REQUIRE_FIELD_KIT") != "1", "Missing campaign review API"
        pytest.skip("requires paired field scoring and read-only Campaign archives")

    def solve(p, h):
        xy = probes(p)
        return {"vm": 1e6 * (1.0 + xy[:, 0] ** 2 + h)[None, :], "u": 1e-5 * (xy.T + 0.1 * h)}

    monkeypatch.setattr(coupon, "solve", solve)
    run(tmp_path, "train", None)
    train_pin = digest(tmp_path / "train.json")
    assert not (tmp_path / "requests").exists()
    run(tmp_path, "query", train_pin)
    assert not (tmp_path / "test").exists()
    query_pin = digest(tmp_path / "query.json")
    run(tmp_path, "review", query_pin)
    test = datasets.ScientificFieldDataset.read(tmp_path / "test/fields")
    assert len(parameters(test)) == 40
    pin = digest(tmp_path / "review.json")

    def forbidden(*args, **kwargs):
        raise AssertionError("No new solve on replay.")

    monkeypatch.setattr(coupon, "solve", forbidden)
    run(tmp_path, "replay", pin)
    if hasattr(learning, "FieldBoundsError"):
        from admission import audit

        report = audit(tmp_path, pin)
        assert report["post_hoc"] and report["review"] == pin
        assert len(report["seeds"]) == 3
        assert len(report["source_vm_min_pa"]) == 9
        assert min(report["source_vm_min_pa"].values()) > 0
        assert digest(tmp_path / "review.json") == pin
    np.savez(tmp_path / "1223111/online.npz", u=np.zeros(1), vm=np.zeros(1))
    with pytest.raises(ValueError, match="prediction changed"):
        run(tmp_path, "replay", pin)


def test_favorable_accuracy_does_not_admit_negative_stress(example):
    if not hasattr(learning, "FieldBoundsError"):
        pytest.skip("requires core field admission")
    from admission import problem, violations

    data = {"vm": np.ones((2, 1, 192)), "u": -np.ones((2, 2, 192))}
    data["vm"][1, 0, 191] = -1e-16
    scores = [{"ratio": 1.01}, {"ratio": 0.97}]
    report = violations(problem(), data, scores)
    assert report["rejected"] == report["rejected_despite_accuracy"] == 1
    assert report["violations"][0]["index"] == 1
    assert data["vm"][1, 0, 191] == -1e-16
    with pytest.raises(ValueError, match="every scored"):
        violations(problem(), data, scores[:1])
    data["u"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        violations(problem(), data, scores)
