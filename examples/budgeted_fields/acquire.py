"""Purchase new training labels and freeze predictions, never read test labels."""

import argparse
import json
from hashlib import sha256
from inspect import signature
from pathlib import Path
from time import perf_counter

import numpy as np
from agentfem import campaigns, datasets, learning
from coupon import adapter, campaign
from design import (
    ARMS,
    FINE,
    SEEDS,
    bind,
    check_split,
    draws,
    holdout,
    predict,
    require_labels,
    select,
)

from agentfem_learning.neural_operators import merge_operator_datasets


def require_review(*, scoring_only=False):
    """Reject an incomplete core before reserving work or writing a protocol."""
    missing = []
    score = getattr(learning, "sampled_field_errors", None)
    try:
        signature(score).bind(None, None, regions={})
    except (TypeError, ValueError):
        missing.append("learning.sampled_field_errors(..., regions=...)")
    if not scoring_only:
        if not callable(getattr(campaigns.Campaign, "input_manifest", None)):
            missing.append("Campaign.input_manifest")
        if not callable(getattr(campaigns, "read_records", None)):
            missing.append("campaigns.read_records")
    if missing:
        raise RuntimeError("Install the paired AgentFEM core; missing " + ", ".join(missing))
    return score


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f"Changed evidence: {path.name}")
        return
    with path.open("x") as stream:
        stream.write(data)


def protocol():
    folder = Path(__file__).parent
    return {
        "source_sha256": {
            name: digest(folder / name) for name in ("acquire.py", "coupon.py", "design.py")
        },
        "rows": check_split(),
        "seeds": SEEDS,
        "arms": ARMS,
        "h": FINE,
    }


def check_records(dataset, folder, ids):
    records = campaigns.read_records(folder)
    if [r.case.case_id for r in records] != list(ids):
        raise ValueError("Wrong cases in archived run.")
    index = [dataset.case_ids.index(key) for key in ids]
    for key in ("u", "vm"):
        if not np.array_equal(
            dataset.fields[key][index], np.array([r.outcome.outputs[key] for r in records])
        ):
            raise ValueError(f"Different {key} in campaign and field dataset.")


def stage(problem, folder, sampling, training=None):
    assembler = adapter()
    if isinstance(sampling, campaigns.SamplingPlan):
        bound = problem.plan(sampling)
        ids = [c.case_id for c in bound.cases]
        if training is not None and set(ids).intersection(training.case_ids):
            raise ValueError("Duplicate fixed case.")
        receipt = {"fixed_ids": ids}
    else:
        ids = list(sampling.case_ids)
        receipt = sampling.summary()
    save(folder / "receipt.json", receipt)
    if (folder / "fields" / "manifest.json").is_file():
        dataset = datasets.ScientificFieldDataset.read(folder / "fields")
    else:
        if isinstance(sampling, campaigns.SamplingPlan):
            report = problem.run(sampling, output_directory=folder)
            if report.failed:
                raise RuntimeError(
                    next(r.error_message for r in report.records if not r.successful)
                )
            dataset = assembler.assemble(report)
            if training is not None:
                dataset = merge_operator_datasets(training, dataset)
        else:
            dataset = assembler.acquire(
                problem, training, sampling, output_directory=folder
            ).training_dataset
        dataset.write(folder / "fields")
    assembler.validate(dataset)
    if (
        dataset.metadata["campaign_scientific_inputs"]["fingerprint"]
        != problem.input_manifest()["fingerprint"]
    ):
        raise ValueError("Scientific inputs differ from the requested coupon.")
    before = [] if training is None else list(training.case_ids)
    if list(dataset.case_ids) != before + ids:
        raise ValueError("Training identity mismatch.")
    if (
        training is not None
        and dataset.subset(range(len(before))).sample_fingerprint != training.sample_fingerprint
    ):
        raise ValueError("An earlier field changed.")
    check_records(dataset, folder, ids)
    return dataset


def benchmark(root):
    if (root / "predictions.json").exists():
        raise FileExistsError("Sealed run: use a new directory or the reviewer.")
    require_review()
    save(root / "protocol.json", protocol())
    problem = campaign(FINE)
    records = []
    for seed in SEEDS:
        pool = bind(problem, draws(seed))
        cases = {case.case_id: case.parameters for case in pool.cases}
        shared = stage(
            problem,
            root / str(seed) / "shared",
            campaigns.explicit(problem.parameter_space, draws(seed)[:8]),
        )
        require_labels(shared, draws(seed)[:8])
        for arm in ARMS:
            folder = root / str(seed) / arm
            started = perf_counter()
            training = shared
            plans = []
            decision_seconds = 0.0
            for batch in range(4):
                before = perf_counter()
                choice = select(pool, training, arm, batch)
                decision_seconds += perf_counter() - before
                path = folder / str(batch)
                training = stage(problem, path, choice, training)
                require_labels(training, [cases[key] for key in training.case_ids])
                plans.append(digest(path / "receipt.json"))
            test = holdout()
            before = perf_counter()
            estimate = predict(training, test)
            elapsed = perf_counter() - before
            destination = folder / "prediction.npz"
            np.savez_compressed(destination, **estimate)
            records.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "training": training.fingerprint,
                    "receipts": plans,
                    "file_sha256": digest(destination),
                    "fit_and_predict_s": elapsed,
                    "decision_s": decision_seconds,
                    "elapsed_excluding_shared_s": perf_counter() - started,
                    "fem_s": sum(
                        c["campaign_duration_seconds"] for c in training.case_metadata
                    ),
                }
            )
            print(
                seed, arm, len(training.case_ids), records[-1]["file_sha256"][:12], flush=True
            )
    save(
        root / "predictions.json",
        {"protocol": digest(root / "protocol.json"), "models": records},
    )
    print("Prediction receipt:", digest(root / "predictions.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    benchmark(parser.parse_args().root)
