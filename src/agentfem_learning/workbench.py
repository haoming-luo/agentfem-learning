"""Local orchestration of trusted fitters. Scientific decisions belong to AgentFEM.

No implicit solves or activation. Acquisition consumes a caller-approved plan;
only the final, frozen set of models may open a fresh confirmation partition.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Real
from time import perf_counter
from types import MappingProxyType

from agentfem import campaigns, datasets, learning, provenance

from .multifidelity import MultiFidelityFitter
from .neural_operators import (
    CampaignAcquisitionPlan,
    NeuralOperatorCampaignAdapter,
    campaign_acquisition_plan,
    operator_ensemble_disagreement,
)


@dataclass(frozen=True)
class FieldStudy:
    """A Campaign adapter plus project-owned input encoding and fitting functions.

    Each fitter receives only a ScientificFieldDataset and returns a bound
    FieldPredictor. request(cases) returns named input arrays in case order.
    Reserve entire validation, calibration and test groups before training.
    """

    pool: campaigns.CampaignPlan
    adapter: NeuralOperatorCampaignAdapter
    request: Callable
    fitters: Mapping[str, Callable]
    validation: tuple
    calibration: tuple
    test: tuple
    group_axes: tuple = ()
    _pool_id: str = field(init=False, repr=False)
    _rows: Mapping = field(init=False, repr=False)

    def __post_init__(self):
        if not hasattr(learning, "evaluate_fields"):
            raise RuntimeError("FieldStudy requires AgentFEM with learning.evaluate_fields.")
        if (
            not callable(self.request)
            or not self.fitters
            or not all(
                isinstance(k, str) and k.strip() == k and k and callable(f)
                for k, f in self.fitters.items()
            )
        ):
            raise ValueError("Supply an input encoder and named training functions.")
        object.__setattr__(self, "fitters", MappingProxyType(dict(self.fitters)))
        object.__setattr__(
            self, "_rows", MappingProxyType({c.case_id: c for c in self.pool.cases})
        )
        for role in ("validation", "calibration", "test", "group_axes"):
            ids = getattr(self, role)
            if isinstance(ids, str):
                raise TypeError("Use a sequence of case IDs or group axes.")
            object.__setattr__(self, role, tuple(ids))
        if len(self.validation) < 2 or not self.calibration or not self.test:
            raise ValueError("Require validation, calibration and confirmation cases.")
        plan = campaign_acquisition_plan(
            self.pool,
            reserved_ids=self.reserved,
            reserved_axes=self.group_axes,
            maximum_candidates=1,
            budget=0,
        )
        object.__setattr__(self, "_pool_id", plan.fingerprint)
        groups = [
            set(self._groups(ids)) for ids in (self.validation, self.calibration, self.test)
        ]
        if sum(map(len, groups)) != len(set.union(*groups)):
            raise ValueError("Reserved groups overlap between partitions.")

    @property
    def reserved(self):
        return self.validation + self.calibration + self.test

    def cases(self, ids):
        """Return ordered cases for a project-owned reference or input adapter."""
        return tuple(self._rows[key] for key in ids)

    def _groups(self, ids):
        if not self.group_axes:
            return tuple(ids)
        return tuple(
            provenance.content_fingerprint(
                {k: 0.0 if c.parameters[k] == 0 else c.parameters[k] for k in self.group_axes}
            )
            for c in self.cases(ids)
        )

    def _plan(self, training, *, budget, maximum_candidates, **options):
        return campaign_acquisition_plan(
            self.pool,
            training=training,
            budget=budget,
            maximum_candidates=maximum_candidates,
            reserved_ids=self.reserved,
            reserved_axes=self.group_axes,
            **options,
        )

    def _validate(self, training):
        self.adapter.validate(training)
        plan = self._plan(None, budget=0, maximum_candidates=1)
        if plan.fingerprint != self._pool_id:
            raise ValueError("Study pool changed.")
        self._plan(training, budget=0, maximum_candidates=1)
        for i, case in enumerate(self.cases(training.case_ids)):
            if any(
                values[i] != case.parameters[k] for k, values in training.parameters.items()
            ):
                raise ValueError("Training parameters differ from Campaign cases.")

    def _fit_ids(self, training):
        keys = dict.fromkeys(training.case_ids)
        for fit in self.fitters.values():
            if isinstance(fit, MultiFidelityFitter):
                keys.update(dict.fromkeys(fit._pool_ids(self)))
        return tuple(keys)

    def fit(self, training):
        """Fit all candidates on the same data. Do not read any review labels."""
        self._validate(training)
        self._fit_ids(training)
        before = training.fingerprint
        models = {}
        seconds = {}
        for name, fit in self.fitters.items():
            start = perf_counter()
            model = fit(training)
            seconds[name] = perf_counter() - start
            if before != training.fingerprint:
                raise ValueError("Training data changed during fitting.")
            if not isinstance(model, learning.FieldPredictor):
                raise TypeError("Each fitter must return a bound FieldPredictor.")
            if (
                models
                and next(iter(models.values())).signature.fingerprint
                != model.signature.fingerprint
            ):
                raise ValueError("Incompatible candidate signatures.")
            if model.model_id in {m.model_id for m in models.values()}:
                raise ValueError("Duplicate candidate identity.")
            models[name] = model
        self._validate(training)
        result = FittedStudy(
            self, training, before, MappingProxyType(models), MappingProxyType(seconds)
        )
        if any(isinstance(fit, MultiFidelityFitter) for fit in self.fitters.values()):
            result._check_requests((*self._fit_ids(training), *self.reserved))
        return result


@dataclass(frozen=True)
class FittedStudy:
    """An offline candidate set, never a deployment authorization."""

    study: FieldStudy
    training: datasets.ScientificFieldDataset
    training_id: str
    models: Mapping
    fit_seconds: Mapping

    def _check(self):
        self.study._validate(self.training)
        self.study._fit_ids(self.training)
        if self.training.fingerprint != self.training_id:
            raise ValueError("Training changed; refit before use.")

    def _check_requests(self, ids):
        # The project may have projected away an axis, e.g. a specimen identifier.
        # Screen exact encoded aliases before paying for new labels. The core
        # performs the full numerical cross-dtype check again at evaluation.
        owners = {}
        for key, group in zip(ids, self.study._groups(ids), strict=True):
            request = self.study.request(self.study.cases([key]))
            identity = self.signature.request_id(request)
            if owners.setdefault(identity, group) != group:
                raise ValueError("Different groups encode the same physical request.")

    def _eligible(self, pending):
        study = self.study
        excluded = set(study._groups(study.reserved))
        occupied = set(self.training.case_ids).union(pending, study.reserved)
        eligible = sorted(set(study._rows) - occupied)
        return [
            k
            for k, g in zip(eligible, study._groups(eligible), strict=True)
            if g not in excluded
        ]

    def propose(
        self,
        *,
        budget,
        maximum_candidates,
        disagreement=True,
        batch_size=64,
        costs=None,
        pending_ids=(),
        minimum_spacing=0.0,
    ):
        """Bound inference memory by scoring only eligible cases in chunks."""
        self._check()
        if type(batch_size) is not int or batch_size < 1 or type(disagreement) is not bool:
            raise ValueError("Require a positive batch size and Boolean disagreement.")
        if isinstance(pending_ids, str):
            raise TypeError("pending_ids must be a collection of case IDs.")
        pending_ids = tuple(pending_ids)
        # Require a nested design before any scoring or spending.
        for fit in self.study.fitters.values():
            if isinstance(fit, MultiFidelityFitter) and set(
                self._eligible(pending_ids)
            ).difference(fit._pool_ids(self.study)):
                raise ValueError("Missing coarse anchors for eligible fine cases.")
        options = {
            "budget": budget,
            "maximum_candidates": maximum_candidates,
            "costs": costs,
            "pending_ids": pending_ids,
            "minimum_spacing": minimum_spacing,
        }
        study = self.study
        base = study._plan(self.training, **options)
        if not disagreement or not base.case_ids:
            return base
        if len(self.models) < 2:
            raise ValueError("Disagreement requires at least two predictors.")
        ids = self._eligible(options["pending_ids"])
        scores = {}
        for offset in range(0, len(ids), batch_size):
            keys = ids[offset : offset + batch_size]
            request = study.request(study.cases(keys))
            predictions = [model(request) for model in self.models.values()]
            risk = operator_ensemble_disagreement(predictions).case_risk
            scores.update(zip(keys, risk, strict=True))
        source = provenance.content_fingerprint(
            {
                "models": {k: m.model_id for k, m in self.models.items()},
                "batch_size": batch_size,
                "method": "ensemble-disagreement.v1",
            }
        )
        self._check()
        return study._plan(self.training, scores=scores, score_source=source, **options)

    def _approve(self, campaign, plan, expected_plan):
        self._check()
        if not isinstance(plan, CampaignAcquisitionPlan):
            raise TypeError("Require a Campaign acquisition plan.")
        receipt = plan.summary()
        study = self.study
        if (
            expected_plan != plan.fingerprint
            or receipt["training_fingerprint"] != self.training_id
            or receipt["campaign"] != campaign.name
            or receipt["pool_fingerprint"]
            != study._plan(self.training, budget=0, maximum_candidates=1).summary()[
                "pool_fingerprint"
            ]
            or receipt["reserved_ids"] != sorted(study.reserved)
            or tuple(receipt["reserved_axes"]) != study.group_axes
        ):
            raise ValueError("Acquisition does not match the approved plan and study.")
        for fit in study.fitters.values():
            if isinstance(fit, MultiFidelityFitter) and not set(plan.case_ids).issubset(
                fit._pool_ids(study)
            ):
                raise ValueError("Missing coarse anchors for proposed fine cases.")
        self._check_requests((*study._fit_ids(self.training), *study.reserved, *plan.case_ids))
        self._check()

    def refine(self, campaign, plan, *, expected_plan, output_directory=None):
        """Spend only the explicitly pinned batch. Refit without replacing this study."""
        self._approve(campaign, plan, expected_plan)
        if "context" in plan.summary():
            raise ValueError("Use the original acquisition ledger to debit this plan.")
        study = self.study
        acquired = study.adapter.acquire(
            campaign, self.training, plan, output_directory=output_directory
        )
        refined = study.fit(acquired.training_dataset)
        if refined.signature.fingerprint != self.signature.fingerprint:
            raise ValueError("Physical field signature changed during refinement.")
        return refined

    @property
    def signature(self):
        """All candidates in this comparison share one physical contract."""
        return next(iter(self.models.values())).signature

    def evaluate(
        self,
        *,
        validation,
        load_calibration,
        expected_plan=None,
        load_test=None,
        limits,
        objective,
        coverage,
        confidence=None,
        regions=None,
        region_limits=None,
        objective_regions=(),
    ):
        """Loaders receive ordered Campaign cases and return only named reference fields."""
        self._check()
        study = self.study
        parts = {
            "training": study._fit_ids(self.training),
            "validation": study.validation,
            "calibration": study.calibration,
            "test": study.test,
        }
        inputs = {k: study.request(study.cases(ids)) for k, ids in parts.items()}

        def load(role, loader):
            def split(groups):
                self._check()
                return groups, inputs[role], loader(study.cases(parts[role]))

            return split

        return learning.evaluate_fields(
            self.models,
            training_ids=study._groups(parts["training"]),
            validation=(study._groups(study.validation), inputs["validation"], validation),
            calibration_ids=study._groups(study.calibration),
            test_ids=study._groups(study.test),
            partition_inputs=inputs,
            limits=limits,
            objective=objective,
            coverage=coverage,
            confidence=confidence,
            regions=regions,
            region_limits=region_limits,
            objective_regions=objective_regions,
            expected_plan=expected_plan,
            load_calibration=load("calibration", load_calibration),
            load_test=None if load_test is None else load("test", load_test),
        )


def assess_field_cost(
    record, *, expected_run, preparation_seconds, online_seconds, reference_seconds
):
    """Compare completed sequential workloads, including the cost of checking.

    Times are project measurements, not certified by the release ledger.
    Supply one checked baseline time per physical request ID. Include all
    attempted models, data and reviews in preparation and all calls in online.
    """
    summary = learning.field_run_summary(record, expected_run=expected_run)
    report = {"run_id": expected_run, "planned": summary["planned"]}
    if summary["unresolved"] or summary["missing"]:
        return {**report, "status": "incomplete"}
    checks = summary["direct_checks"]
    if checks["misses"] or checks["resolved"] != summary["counts"]["direct"]:
        return {**report, "status": "unverified"}
    if not isinstance(reference_seconds, Mapping) or set(reference_seconds) != set(
        record["requests"]
    ):
        raise ValueError("Provide one measured baseline per planned request ID.")
    for value in (preparation_seconds, online_seconds, *reference_seconds.values()):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("Timings must be finite, positive seconds.")
    if online_seconds < math.fsum(d["elapsed_seconds"] for d in record["decisions"]):
        raise ValueError("Sequential measurement excludes part of the recorded decisions.")
    baseline = math.fsum(reference_seconds.values())
    saving = baseline - online_seconds
    return {
        **report,
        "status": "estimated" if saving > 0 else "no_saving",
        "reference_calls": summary["reference_calls"],
        "preparation_seconds": float(preparation_seconds),
        "online_seconds": float(online_seconds),
        "baseline_seconds": baseline,
        "break_even_cohorts": math.ceil(preparation_seconds / saving) if saving > 0 else None,
    }


def audit_field_trials(trials, *, expected_runs, preparation_seconds, iid_confidence=None):
    """Compare paired timing repeats on one fixed, independently checked cohort.

    trials are (field_run, complete online seconds, reference seconds by request).
    Repetitions measure timing variation, not additional independent evidence.
    Supply iid_confidence only for a prespecified random cohort and fixed policy.
    """
    from statistics import median

    trials = tuple(trials)
    pins = tuple(expected_runs)
    if len(pins) < 3 or len(set(pins)) != len(pins) or len(trials) != len(pins):
        raise ValueError("Require at least three distinct pinned trials, in order.")
    rows = []
    profiles = set()
    for (record, elapsed, baseline), pin in zip(trials, pins, strict=True):
        report = assess_field_cost(
            record,
            expected_run=pin,
            preparation_seconds=preparation_seconds,
            online_seconds=elapsed,
            reference_seconds=baseline,
        )
        rows.append(report)
        profiles.add(
            provenance.content_fingerprint(
                {
                    **{k: v for k, v in record.items() if k not in ("run_id", "decisions")},
                    "decisions": [
                        {k: v for k, v in row.items() if k != "elapsed_seconds"}
                        for row in record["decisions"]
                    ],
                }
            )
        )

    result = {"schema": "learning.field-trials.v1", "trials": rows}
    if len(profiles) != 1:
        return {**result, "status": "inconsistent"}
    audit = learning.field_run_summary(
        trials[0][0], expected_run=pins[0], iid_confidence=iid_confidence
    )
    result["cohort"] = audit
    if rows[0]["status"] in {"incomplete", "unverified"}:
        return {**result, "status": rows[0]["status"]}
    savings = [row["baseline_seconds"] - row["online_seconds"] for row in rows]
    ratios = [row["baseline_seconds"] / row["online_seconds"] for row in rows]
    worst = min(savings)
    return {
        **result,
        "status": "estimated" if worst > 0 else "no_saving" if max(savings) <= 0 else "mixed",
        "speedup": {"min": min(ratios), "median": median(ratios), "max": max(ratios)},
        "median_saved_seconds": median(savings),
        "break_even_cohorts": math.ceil(preparation_seconds / worst) if worst > 0 else None,
    }
