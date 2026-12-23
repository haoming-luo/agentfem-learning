"""Equal-credit study of pure inference versus a paid coarse solve.

No fine query labels are used here. Production requires a separate validation
and routing policy: the ellipse diagnostic deliberately exercises extrapolation.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
from acquire import digest
from coupon import campaign
from design import CHECK, FINE, bind, check_split, draws, features, parameters
from review import fields_at

from agentfem_learning.neural_operators import CoarseFieldCorrector, paired_field_differences
from agentfem_learning.reduced import KernelFieldRegressor

SEEDS = (1223111, 1223112, 1223113)
COARSE = 0.060
KERNEL = {"length_scale": 0.5, "regularization": 1e-7}
ASSUMPTION = "Same coupon, oriented probes, load and recovery; only h changes."
SCHEDULE = {
    "fine": (24, 0, 0),
    "offline": (16, 48, 0),
    "online": (14, 20, 40),
    "raw": (0, 0, 40),
}


def holdout_rows():
    rows = draws(1223198, 40)
    return [*rows[:20], *[{**p, "aspect": 0.72} for p in rows[20:]]]


def design_rows():
    train = {str(s): draws(s, 48) for s in SEEDS}
    test = holdout_rows()
    previous = [*check_split(), *draws(1223110, 14)]
    all_rows = [*previous, *test, *(p for cases in train.values() for p in cases)]
    triples = {
        (round(p["left"], 10), round(p["right"], 10), round(p["spacing"], 10)) for p in all_rows
    }
    if len(triples) != len(all_rows) or any(a == b for a, b, _ in triples):
        raise ValueError("Old study, pricing or cohort overlap.")
    return train, test


def protocol():
    train, test = design_rows()
    files = (
        "fidelity.py",
        "fidelity_trial.py",
        "acquire.py",
        "review.py",
        "design.py",
        "coupon.py",
    )
    return {
        "version": "coupon-multifidelity-v1",
        "train": train,
        "test": test,
        "sha256": {k: digest(Path(__file__).with_name(k)) for k in files},
        "h": [COARSE, FINE, CHECK],
        "prices": {"fine": 6, "coarse": 1},
        "methods": {key: list(v) for key, v in SCHEDULE.items()},
    }


def fields(dataset):
    return {k: dataset.fields[k] for k in ("vm", "u")}


def load_batch(folder, rows, h, *, solve):
    from coupon import adapter
    from review import read

    problem = campaign(h)
    pool = bind(problem, rows)
    path = folder / "fields"
    if solve and not (path / "manifest.json").exists():
        started = perf_counter()
        report = problem.run(pool, output_directory=folder)
        solved = perf_counter()
        if report.failed:
            raise RuntimeError(
                next(r.error_message for r in report.records if not r.successful)
            )
        adapter().assemble(report).write(path)
        from acquire import save

        save(
            folder / "timings.json",
            {"campaign_s": solved - started, "assembly_and_write_s": perf_counter() - solved},
        )
    cases = {case.case_id: case.parameters for case in pool.cases}
    data = fields_at(folder, problem, cases, None, tuple(cases))
    records = read(folder / "report.json")["records"]
    durations = [row["duration_seconds"] for row in records]
    if durations != [item["campaign_duration_seconds"] for item in data.case_metadata]:
        raise ValueError("Campaign timing data does not match field evidence.")
    times = read(folder / "timings.json")
    if set(times) != {"campaign_s", "assembly_and_write_s"} or not all(
        np.isfinite(s) and s > 0 for s in (*times.values(), *durations)
    ):
        raise ValueError("Expected positive campaign and assembly timings.")
    return data, {
        "data": data.fingerprint,
        "durations": durations,
        **times,
        "report": digest(folder / "report.json"),
        "reused": sum(r["reused"] for r in records),
    }


def charge(arm, fine_seconds, coarse_seconds, query_seconds):
    nf, nc, nq = SCHEDULE[arm]
    if (len(fine_seconds), len(coarse_seconds), len(query_seconds)) != (24, 48, 40):
        raise ValueError("Incomplete cost ledger.")
    prices = (*fine_seconds[:nf], *coarse_seconds[:nc], *query_seconds[:nq])
    if any(not np.isfinite(cost) or cost <= 0 for cost in prices):
        raise ValueError("Missing case charges.")
    return {
        "credits": 6 * nf + nc + nq,
        "training_fem_s": sum(prices[: nf + nc]),
        "request_fem_s": sum(prices[nf + nc :]),
        "total_fem_s": sum(prices),
    }


def offline_predict(arm, coarse, fine, test):
    if arm not in ("fine", "offline"):
        raise ValueError("Request-time FEM is a separate stage.")
    nf, nc, _ = SCHEDULE[arm]
    if fine.case_count != nf or (coarse is not None and coarse.case_count != nc):
        raise ValueError("Unexpected training allowance.")
    started = perf_counter()
    x = features(parameters(fine))
    if arm == "fine":
        if coarse is not None:
            raise ValueError("Fine-only comparator takes no coarse samples.")
        direct = KernelFieldRegressor.fit(x, fields(fine), **KERNEL)
        models = [direct]
    else:
        if coarse is None:
            raise ValueError("Offline correction requires coarse labels.")
        delta = paired_field_differences(coarse, fine, assumption=ASSUMPTION)
        base = KernelFieldRegressor.fit(features(parameters(coarse)), fields(coarse), **KERNEL)
        residual = KernelFieldRegressor.fit(
            x, {k: delta.fields["delta_" + k] for k in ("u", "vm")}, **KERNEL
        )
        models = [base, residual]
    ready = perf_counter()
    q = features(test)
    responses = [fit(q) for fit in models]
    result = {key: sum(row[key] for row in responses) for key in ("vm", "u")}
    done = perf_counter()
    return (
        result,
        [m.summary() for m in models],
        {"fit_s": ready - started, "inference_s": done - ready},
    )


def fit_online(coarse, fine):
    nf, nc, _ = SCHEDULE["online"]
    if (fine.case_count, coarse.case_count) != (nf, nc):
        raise ValueError("Unexpected correction allowance.")
    return CoarseFieldCorrector.fit(
        coarse, fine, feature="vm", scale=1e6, rank=8, assumption=ASSUMPTION, **KERNEL
    )
