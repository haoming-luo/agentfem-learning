"""Run or replay one tranche. Each tranche needs the previous receipt."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from acquire import digest, require_review, save
from design import CHECK, FINE
from fidelity import (
    COARSE,
    SCHEDULE,
    charge,
    fields,
    fit_online,
    load_batch,
    offline_predict,
    protocol,
)
from review import beats, evaluate, read, take

STAGES = ("train", "query", "review")


def evidence(archive, proposed, *, write):
    """Only solve-free timing samples may vary on replay."""
    if write:
        save(archive, proposed)
        return proposed
    actual = read(archive)
    expected = json.loads(json.dumps(proposed, allow_nan=False))
    timing = actual.pop("seconds")
    new = expected.pop("seconds")
    if (
        expected != actual
        or set(timing) != set(new)
        or not all(type(v) is float and np.isfinite(v) and v > 0 for v in timing.values())
    ):
        raise ValueError(f"Replay differs from {archive.name}.")
    return {**actual, "seconds": timing}


def snapshot(path, predictions, write):
    if write:
        np.savez_compressed(path, **predictions)
    with np.load(path, allow_pickle=False) as saved:
        if (
            len(saved.files) != len(predictions)
            or set(saved.files) != set(predictions)
            or not all(
                np.array_equal(saved[k], v) and np.isfinite(v).all()
                for k, v in predictions.items()
            )
        ):
            raise ValueError(f"Field prediction changed in {path.name}.")
    return digest(path)


def train(root, spec, write):
    data = {}
    online = {}
    manifest = {"protocol": digest(root / "protocol.json"), "models": {}, "seconds": {}}
    for seed, rows in spec["train"].items():
        folder = root / seed
        fine, fine_record = load_batch(folder / "fine", rows[:24], FINE, solve=write)
        coarse, coarse_record = load_batch(folder / "coarse", rows, COARSE, solve=write)
        record = {"fine_labels": fine_record, "coarse_labels": coarse_record}
        for arm in ("fine", "offline"):
            nf, nc, _ = SCHEDULE[arm]
            result, models, times = offline_predict(
                arm, coarse if nc else None, fine.subset(range(nf)), spec["test"]
            )
            data[seed, arm] = result
            record[arm] = {
                "sha256": snapshot(folder / (arm + ".npz"), result, write),
                "models": models,
            }
            manifest["seconds"].update({f"{seed}_{arm}_{k}": v for k, v in times.items()})
        start = perf_counter()
        online[seed] = fit_online(coarse.subset(range(20)), fine.subset(range(14)))
        manifest["seconds"][seed + "_online_fit_s"] = perf_counter() - start
        record["online"] = online[seed].summary()
        manifest["models"][seed] = record
        if write:
            print("sealed training rows", seed, flush=True)
    training = evidence(root / "train.json", manifest, write=write)
    return training, data, online


def query(root, spec, training, data, models, write):
    low, record = load_batch(root / "requests", spec["test"], COARSE, solve=write)
    manifest = {
        "train": digest(root / "train.json"),
        "request": record,
        "answers": {},
        "seconds": {},
        "costs": {},
    }
    for seed, model in models.items():
        start = perf_counter()
        estimate = model(low)
        manifest["seconds"][seed + "_online_predict_s"] = perf_counter() - start
        manifest["answers"][seed] = snapshot(root / seed / "online.npz", estimate, write)
        data[seed, "online"] = estimate
        data[seed, "raw"] = fields(low)
        labels = training["models"][seed]
        manifest["costs"][seed] = {
            arm: charge(
                arm,
                labels["fine_labels"]["durations"],
                labels["coarse_labels"]["durations"],
                record["durations"],
            )
            for arm in SCHEDULE
        }
    return evidence(root / "query.json", manifest, write=write)


def assess(root, spec, data, write):
    cases = spec["test"]
    ids = list(range(0, 40, 5))
    ref, ref_record = load_batch(root / "test", cases, FINE, solve=write)
    check, check_record = load_batch(
        root / "check", [cases[i] for i in ids], CHECK, solve=write
    )
    pairs = (("offline", "fine"), ("online", "fine"), ("online", "raw"))
    summary = {
        "query": digest(root / "query.json"),
        "groups": {},
        "test": ref_record,
        "check": check_record,
    }
    for start, name in ((0, "circle"), (20, "ellipse")):
        index = slice(start, start + 20)
        audit = slice(start // 5, (start + 20) // 5)
        stability = evaluate(take(fields(check), audit), take(fields(ref), ids[audit]))
        group = {"mesh": stability, "arms": {}}
        for seed in spec["train"]:
            group["arms"][seed] = {
                arm: evaluate(take(fields(ref), index), take(data[seed, arm], index))
                for arm in SCHEDULE
            }
        group["wins"] = {
            a + "_vs_" + b: stability["passed"] == 4
            and all(beats(arms[b], arms[a]) for arms in group["arms"].values())
            for a, b in pairs
        }
        summary["groups"][name] = group
    summary["wins"] = {
        k: all(g["wins"][k] for g in summary["groups"].values())
        for k in summary["groups"]["circle"]["wins"]
    }
    summary["beats_both"] = (
        summary["wins"]["online_vs_fine"] and summary["wins"]["online_vs_raw"]
    )
    if write:
        save(root / "review.json", summary)
    elif read(root / "review.json") != summary:
        raise ValueError("Scoring differs from review.")
    print("Comparison", summary["wins"])


def run(root, stage, pin):
    start = perf_counter()
    if stage not in (*STAGES, "replay"):
        raise ValueError("Unknown stage.")
    if stage == "train":
        if pin is not None:
            raise ValueError("The first stage has no previous receipt.")
    else:
        expected = {"query": "train", "review": "query", "replay": "review"}[stage]
        if not pin or digest(root / (expected + ".json")) != pin:
            raise ValueError("Missing or incorrect previous receipt pin.")
    if stage != "replay" and (root / (stage + ".json")).exists():
        raise FileExistsError("Already sealed; replay or use a new directory.")
    require_review()
    spec = protocol()
    if stage == "train":
        save(root / "protocol.json", spec)
    if spec != read(root / "protocol.json"):
        raise ValueError("Inputs, prices or study implementation changed.")
    if stage == "train" and any((root / key).exists() for key in ("requests", "test", "check")):
        raise ValueError("Cannot fit in a directory with query labels.")
    if stage == "query" and any((root / key).exists() for key in ("test", "check")):
        raise ValueError("Cannot query in a directory with reference labels.")
    training, predictions, models = train(root, spec, stage == "train")
    if stage != "train":
        query(root, spec, training, predictions, models, stage == "query")
    if stage in ("review", "replay"):
        assess(root, spec, predictions, stage == "review")
    target = "review" if stage == "replay" else stage
    print(
        stage, digest(root / (target + ".json")), f"{perf_counter() - start:.5f} s", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=(*STAGES, "replay"))
    parser.add_argument("--pin", help="Independent digest from the preceding stage")
    args = parser.parse_args()
    run(args.root, args.stage, args.pin)
