"""Sample-level model selection with a single untouched evaluation partition."""

from collections.abc import Mapping
from numbers import Real

import numpy as np
from agentfem.provenance import content_fingerprint

from .experimental import uniaxial_stress_metrics, validate_sample_partitions


def compare_histories(
    histories,
    candidates,
    *,
    fit,
    validation,
    held_out,
    tolerance,
    load_held_out=None,
    limits=None,
    validation_only=False,
    candidate_ids=None,
    expected_selection=None,
):
    """Fit factories on training histories, select by worst validation NRMSE.

    Each factory returns a function of (coordinate, strain) predicting stress
    in Pa from a fresh state. The test labels never reach either callable.
    Explicit out-of-domain refusals disqualify the whole candidate, never
    just the difficult sample. Other material and programming errors propagate.

    To keep test files sealed, supply only fit and validation histories and
    a load_held_out(ids) callback. It runs once after selection, never when
    all candidates fail. Returned identities must match the planned split.
    Optional limits are worst-specimen upper bounds on stress or work errors,
    applied in addition to NRMSE in both partitions. They do not change ranking.

    With validation_only, provide the planned test IDs but no test samples
    or loader. Bind each fitted recipe to a stable candidate ID, then supply
    the saved selection_id as expected_selection on a second call with a
    loader. A changed development split, recipe or decision stops the replay
    before the test histories are opened.
    """

    def valid_limit(value):
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and np.isfinite(value)
            and value >= 0
        )

    if not candidates or not valid_limit(tolerance):
        raise ValueError("Require candidates and a finite non-negative tolerance.")
    tolerance = float(tolerance)
    candidates = dict(candidates)
    if not isinstance(validation_only, bool) or (validation_only and load_held_out is not None):
        raise ValueError("validation_only requires a Boolean and no held-out loader.")
    if candidate_ids is not None:
        if (
            not isinstance(candidate_ids, Mapping)
            or set(candidate_ids) != set(candidates)
            or not all(isinstance(v, str) and v.strip() for v in candidate_ids.values())
        ):
            raise ValueError("Provide a stable identity for every candidate.")
        candidate_ids = dict(candidate_ids)
    if expected_selection is not None and (
        candidate_ids is None
        or load_held_out is None
        or not isinstance(expected_selection, str)
        or not expected_selection.strip()
    ):
        raise ValueError("Pinning a selection requires candidate IDs and a deferred loader.")
    if not all(isinstance(k, str) and k.strip() and callable(v) for k, v in candidates.items()):
        raise ValueError("Provide named, callable model factories.")
    if any(isinstance(group, str) for group in (fit, validation, held_out)):
        raise ValueError("Provide sequences of sample IDs, not individual strings.")
    allowed = {
        "maximum_absolute_stress_error_pa",
        "stress_rmse_pa",
        "stress_mae_pa",
        "absolute_work_error_j_per_m3",
        "signed_work_relative_error",
    }
    limits = {} if limits is None else dict(limits)
    if not set(limits) <= allowed or not all(valid_limit(v) for v in limits.values()):
        raise ValueError("Require known error limits with finite non-negative bounds.")
    limits = {key: float(v) for key, v in limits.items()}
    rows = tuple(histories)
    samples = {row.sample_id: row for row in rows}
    if len(rows) != len(samples):
        raise ValueError("Duplicate sample ID.")
    reserved = tuple(held_out)
    available = set(samples)
    deferred = validation_only or load_held_out is not None
    if deferred:
        if (not validation_only and not callable(load_held_out)) or available.intersection(
            reserved
        ):
            raise ValueError("Deferred evaluation requires a loader and unopened test samples.")
        available.update(reserved)
    split = validate_sample_partitions(
        available, fit=fit, validation=validation, held_out=reserved
    )
    seen = {}

    def check_partition(partition, names):
        for name in names:
            row = samples[name]
            if np.ptp(row.stress) == 0:
                raise ValueError("Constant stress has no normalization range.")
            group = str(row.metadata.get("specimen_id", row.source_sha256)).strip()
            if not group or row.metadata.get("specimen_id", group) is None:
                raise ValueError("Empty specimen identity.")
            for key in (
                ("source", row.source_sha256),
                ("specimen", group),
                ("history", row.sample_fingerprint),
            ):
                if seen.setdefault(key, partition) != partition:
                    raise ValueError("Source or specimen crosses partitions.")

    for partition, names in split.items():
        if partition != "held_out" or not deferred:
            check_partition(partition, names)

    def identity(names):
        return content_fingerprint([samples[name].summary() for name in names])

    def evaluate(model, names):
        metrics = {}
        for name in names:
            row = samples[name]
            try:
                prediction = model(row.coordinate.copy(), row.strain.copy())
            except RuntimeError as exc:
                if getattr(exc, "status", None) != "out_of_domain":
                    raise
                from agentfem.constitutive import MaterialApplicabilityError

                if not isinstance(exc, MaterialApplicabilityError):
                    raise
                return {
                    "samples": metrics,
                    "worst_nrmse": None,
                    "failure": {"sample_id": name, "code": exc.code, "message": str(exc)},
                }
            metrics[name] = uniaxial_stress_metrics(row, prediction)
        worst = max(m["stress_range_normalized_rmse"] for m in metrics.values())
        if not np.isfinite(worst):
            raise ValueError("Non-finite stress comparison.")
        violations = {
            key: [name for name, row in metrics.items() if row[key] > limit]
            for key, limit in limits.items()
        }
        return {
            "samples": metrics,
            "worst_nrmse": worst,
            "violations": {k: v for k, v in violations.items() if v},
        }

    training = tuple(samples[name] for name in split["fit"])
    development = split["fit"] + split["validation"]
    before = identity(development) if candidate_ids is not None else None
    models, scores = {}, {}
    for name, factory in candidates.items():
        models[name] = factory(training)
        if before is not None and before != identity(development):
            raise ValueError("Development histories changed during fitting.")
    for name, model in models.items():
        scores[name] = evaluate(model, split["validation"])
        if before is not None and before != identity(development):
            raise ValueError("Development histories changed during model selection.")

    def passes_stress(score):
        return (
            score is not None
            and score["worst_nrmse"] is not None
            and score["worst_nrmse"] <= tolerance
        )

    def passes(score):
        return passes_stress(score) and not score["violations"]

    eligible = [name for name, score in scores.items() if passes(score)]
    selected = min(eligible, key=lambda name: (scores[name]["worst_nrmse"], name), default=None)
    decision = {
        "selected": selected,
        "partitions": split,
        "validation": scores,
        "tolerance": tolerance,
        "limits": limits,
    }
    if candidate_ids is not None:
        decision.update(candidate_ids=candidate_ids, development_id=before)
        selection_id = content_fingerprint(decision)
        if expected_selection is not None and selection_id != expected_selection:
            raise ValueError("Frozen selection mismatch; held-out data not loaded.")
        decision["selection_id"] = selection_id
    if selected is not None and load_held_out is not None:
        loaded = tuple(load_held_out(reserved))
        if len(loaded) != len(reserved) or {r.sample_id for r in loaded} != set(reserved):
            raise ValueError("Deferred sample IDs do not match planned held_out partition.")
        samples.update((r.sample_id, r) for r in loaded)
        check_partition("held_out", reserved)
    test = None
    if selected is not None and not validation_only:
        if candidate_ids is not None:
            decision["held_out_id"] = identity(reserved)
        test = evaluate(models[selected], reserved)
        if candidate_ids is not None and identity(reserved) != decision["held_out_id"]:
            raise ValueError("Held-out histories changed during confirmation.")
    return {
        **decision,
        **({"validation_only": True} if validation_only else {}),
        "held_out": test,
        "stress_gate_passed": passes_stress(test),
        "passed": passes(test),
        "sample_fingerprints": {
            name: samples[name].sample_fingerprint
            for names in split.values()
            for name in names
            if name in samples
        },
        "held_out_loaded": not deferred or test is not None,
        "sources": {
            name: samples[name].source_sha256
            for names in split.values()
            for name in names
            if name in samples
        },
    }
