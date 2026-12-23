"""Verify locked predictions before solving any independent test problems."""

import argparse
import json
from pathlib import Path

import numpy as np
from acquire import check_records, digest, protocol, require_review, save
from agentfem import datasets
from coupon import adapter, campaign
from design import (
    ARMS,
    CHECK,
    FINE,
    SEEDS,
    bind,
    draws,
    holdout,
    predict,
    require_labels,
    select,
)


def read(path):
    return json.loads(path.read_bytes())


def fields_at(folder, problem, cases, before, ids):
    data = datasets.ScientificFieldDataset.read(folder / "fields")
    adapter().validate(data)
    if (
        data.metadata["campaign_scientific_inputs"]["fingerprint"]
        != problem.input_manifest()["fingerprint"]
    ):
        raise ValueError("Scientific problem changed.")
    if tuple(data.case_ids) != (*(() if before is None else before.case_ids), *ids):
        raise ValueError("Changed sequence of acquired IDs.")
    if (
        before is not None
        and data.subset(range(before.case_count)).sample_fingerprint
        != before.sample_fingerprint
    ):
        raise ValueError("Changed training history.")
    require_labels(data, [cases[key] for key in data.case_ids])
    check_records(data, folder, ids)
    return data


def replay(root, expected):
    """No solves or writes: reconstruct every action and model from the saved records."""
    summary = root / "predictions.json"
    if digest(summary) != expected:
        raise ValueError("Prediction receipt differs from the independent pin.")
    require_review()
    record = read(summary)
    if record["protocol"] != digest(root / "protocol.json") or read(
        root / "protocol.json"
    ) != json.loads(json.dumps(protocol())):
        raise ValueError("Problem definition or split differs.")
    models = record["models"]
    if [(item["seed"], item["arm"]) for item in models] != [
        (s, a) for s in SEEDS for a in ARMS
    ]:
        raise ValueError("Missing or repeated arm.")
    problem = campaign(FINE)
    predictions = {}
    for item in models:
        seed, arm = item["seed"], item["arm"]
        pool = bind(problem, draws(seed))
        cases = {case.case_id: case.parameters for case in pool.cases}
        first = tuple(cases)[:8]
        shared = root / str(seed) / "shared"
        if read(shared / "receipt.json") != {"fixed_ids": list(first)}:
            raise ValueError("Changed initial design.")
        data = fields_at(shared, problem, cases, None, first)
        folder = root / str(seed) / arm
        receipts = []
        for batch in range(4):
            selection = select(pool, data, arm, batch)
            path = folder / str(batch)
            receipts.append(digest(path / "receipt.json"))
            archived = read(path / "receipt.json")
            if arm == "fixed":
                ids = [case.case_id for case in problem.plan(selection).cases]
                if archived != {"fixed_ids": ids}:
                    raise ValueError("Changed fixed selection.")
            else:
                selection.verify(archived)
                ids = selection.case_ids
            data = fields_at(path, problem, cases, data, ids)
        if (
            receipts != item["receipts"]
            or data.fingerprint != item["training"]
            or data.case_count != 24
        ):
            raise ValueError("Selection evidence differs.")
        if sum(c["campaign_duration_seconds"] for c in data.case_metadata) != item["fem_s"]:
            raise ValueError("Changed FEM charge.")
        path = folder / "prediction.npz"
        if digest(path) != item["file_sha256"]:
            raise ValueError("Prediction bytes changed.")
        restored = predict(data, holdout())
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(restored) or not all(
                np.allclose(archive[k], v, rtol=1e-10, atol=1e-13) for k, v in restored.items()
            ):
                raise ValueError("Predictor cannot be reproduced.")
            predictions[(seed, arm)] = {k: archive[k] for k in restored}
    return predictions


def error(reference, estimate, score):
    """One ratio per limit per case, never the stress maximum over the continuum."""
    i = np.arange(192)
    regions = {
        "left_inner": i < 24,
        "right_inner": (i >= 96) & (i < 120),
        "outer": i % 96 >= 24,
    }
    vm = score(reference["vm"], estimate["vm"], regions=regions)
    u = score(reference["u"], estimate["u"])
    ratios = [vm["all"]["worst_l2"] / 0.10, u["all"]["worst_l2"] / 0.05]
    for name in regions:
        ratios.extend([vm[name]["worst_l2"] / 0.05, vm[name]["worst_linf"] / 0.08])
    return {
        "u": u["all"]["worst_l2"],
        "vm": {
            name: {k: row[k] for k in ("worst_l2", "worst_linf")} for name, row in vm.items()
        },
        "ratio": max(ratios),
    }


def evaluate(reference, estimate):
    if set(reference) != {"vm", "u"} or set(estimate) != set(reference):
        raise ValueError("Expected registered displacement and stress fields.")
    n = len(reference["vm"])
    if not n:
        raise ValueError("Expected non-empty field rows.")
    for key, channels in (("vm", 1), ("u", 2)):
        if any(d[key].shape != (n, channels, 192) for d in (reference, estimate)):
            raise ValueError("Field rows, components or probes do not match.")

    def row(d, j):
        return {k: v[j : j + 1] for k, v in d.items()}

    score = require_review(scoring_only=True)
    rows = [error(row(reference, j), row(estimate, j), score) for j in range(n)]
    ratios = np.array([r["ratio"] for r in rows])
    return {
        "passed": int(np.sum(ratios <= 1)),
        "total": n,
        "median": float(np.median(ratios)),
        "worst": float(ratios.max()),
        "cases": rows,
    }


def beats(fixed, candidate):
    return (
        candidate["total"] == fixed["total"]
        and candidate["passed"] >= fixed["passed"]
        and candidate["median"] < fixed["median"]
        and candidate["worst"] <= fixed["worst"]
    )


def references(folder, rows, h, solve):
    problem = campaign(h)
    pool = bind(problem, rows)
    path = folder / "fields"
    if solve and not (path / "manifest.json").exists():
        report = problem.run(pool, output_directory=folder)
        if report.failed:
            raise RuntimeError(
                next(r.error_message for r in report.records if not r.successful)
            )
        adapter().assemble(report).write(path)
    cases = {case.case_id: case.parameters for case in pool.cases}
    data = fields_at(folder, problem, cases, None, tuple(cases))
    return {k: data.fields[k] for k in ("vm", "u")}


def take(fields, ids):
    return {k: v[ids] for k, v in fields.items()}


def review(root, pin, solve):
    predictions = replay(root, pin)
    test = holdout()
    check = list(range(0, 40, 5))
    fine = references(root / "test", test, FINE, solve)
    refined = references(root / "check", [test[i] for i in check], CHECK, solve)
    groups = {}
    wins = {arm: True for arm in ARMS[1:]}
    for start, name in ((0, "circle"), (20, "ellipse")):
        rows = slice(start, start + 20)
        cross = slice(start // 5, (start + 20) // 5)
        stability = evaluate(take(refined, cross), take(fine, check[cross]))
        groups[name] = {"mesh": stability, "arms": {}}
        for seed in SEEDS:
            stats = {
                arm: evaluate(take(fine, rows), take(predictions[(seed, arm)], rows))
                for arm in ARMS
            }
            groups[name]["arms"][str(seed)] = stats
            for arm in wins:
                wins[arm] &= stability["passed"] == 4 and beats(stats["fixed"], stats[arm])
    report = {
        "prediction_pin": pin,
        "groups": groups,
        "strict_wins": wins,
        "test_manifest": digest(root / "test" / "fields" / "manifest.json"),
        "check_manifest": digest(root / "check" / "fields" / "manifest.json"),
    }
    if solve:
        save(root / "review.json", report)
    elif read(root / "review.json") != report:
        raise ValueError("Review differs from replay.")
    print("Comparison:", wins, "; review:", digest(root / "review.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument(
        "--solve", action="store_true", help="Authorize 40 references and 8 crosschecks"
    )
    args = parser.parse_args()
    review(args.root, args.pin, args.solve)
