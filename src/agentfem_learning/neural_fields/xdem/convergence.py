"""Memory-bounded multi-axis convergence evidence for finite-domain XDEM."""

from __future__ import annotations

import gc
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class XDEMConvergenceCase:
    axis: str
    level: str
    controls: Mapping[str, object]
    metrics: Mapping[str, float]
    tips: Mapping[str, Mapping[str, float]]
    field_accepted: bool | None = None

    def summary(self) -> dict[str, object]:
        return {
            "axis": self.axis,
            "level": self.level,
            "controls": dict(self.controls),
            "metrics": dict(self.metrics),
            "field_accepted": self.field_accepted,
            "tips": {name: dict(values) for name, values in self.tips.items()},
        }


@dataclass(frozen=True)
class XDEMMultiAxisConvergenceReport:
    cases: tuple[XDEMConvergenceCase, ...]
    relative_tolerance: float = 0.08
    path_variation_tolerance: float = 0.08
    required_tip_ids: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cases = tuple(self.cases)
        if not cases:
            raise ValueError("XDEMMultiAxisConvergenceReport requires cases.")
        for tolerance in (self.relative_tolerance, self.path_variation_tolerance):
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError("Convergence tolerances must be finite and non-negative.")
        levels = [(case.axis, case.level) for case in cases]
        if len(set(levels)) != len(levels):
            raise ValueError("Duplicate convergence level on the same axis.")
        grids = [
            (case.axis, case.controls["training_grid"])
            for case in cases
            if case.axis in ("integration", "quadrature") and "training_grid" in case.controls
        ]
        if len(set(grids)) != len(grids):
            raise ValueError("Duplicate training grid on the same convergence axis.")
        if len(set(self.required_tip_ids)) != len(self.required_tip_ids):
            raise ValueError("Duplicate required tip identity.")
        for case in cases:
            if not case.axis or not case.level or not case.tips:
                raise ValueError("A convergence case requires axis, level and tip evidence.")
            if not all(np.isfinite(value) for value in case.metrics.values()):
                raise ValueError("Convergence evidence contains a non-finite metric.")
            for tip in case.tips.values():
                if not all(
                    np.isfinite(tip[key])
                    for key in ("k_i", "k_ii", "j_integral", "path_variation")
                ):
                    raise ValueError("Non-finite crack tip evidence.")
                if tip["path_variation"] < 0:
                    raise ValueError("Path variation cannot be negative.")
        object.__setattr__(self, "cases", cases)
        object.__setattr__(
            self, "required_tip_ids", tuple(str(item) for item in self.required_tip_ids)
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def axes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(case.axis for case in self.cases))

    def axis_status(self, axis: str) -> dict[str, object]:
        selected = [case for case in self.cases if case.axis == str(axis)]
        if len(selected) < 2:
            return {"axis": axis, "status": "insufficient", "maximum_change": None}
        expected = set(self.required_tip_ids) or set().union(*(set(c.tips) for c in self.cases))
        if axis not in ("seed", "quadrature"):
            return self._pair_status(selected[-2], selected[-1], expected)
        # Neither seeds nor tilings have a refinement order. A first draw cannot be
        # discarded just because the last two happen to agree.
        pairs = [self._pair_status(a, b, expected) for a, b in combinations(selected, 2)]
        worst = max(pairs, key=lambda row: row["maximum_change"] or 0.0)
        return {
            **worst,
            "status": "accepted"
            if all(p["status"] == "accepted" for p in pairs)
            else "uncertain",
            "complete_tip_set": all(p["complete_tip_set"] for p in pairs),
            "maximum_path_variation": max(
                (
                    p["maximum_path_variation"]
                    for p in pairs
                    if p["maximum_path_variation"] is not None
                ),
                default=None,
            ),
            "pairs": pairs,
        }

    def _pair_status(self, left, right, expected):
        changes = []
        common = set(left.tips).intersection(right.tips)
        detail = {}
        for tip_id in sorted(common):
            values = {}
            for name in ("k_i", "k_ii", "j_integral"):
                a = float(left.tips[tip_id][name])
                b = float(right.tips[tip_id][name])
                values[name] = abs(b - a) / max(abs(a), abs(b), 1.0e-14)
                changes.append(values[name])
            # Diagnostic only: quantify near-zero mode noise on the mixed-mode scale.
            u, v = (
                complex(case.tips[tip_id]["k_i"], case.tips[tip_id]["k_ii"])
                for case in (left, right)
            )
            values["sif_vector"] = abs(v - u) / max(abs(u), abs(v), 1.0e-14)
            detail[tip_id] = values
        maximum = max(changes, default=None)
        maximum_path_variation = max(
            (
                float(case.tips[tip_id]["path_variation"])
                for case in (left, right)
                for tip_id in common
            ),
            default=None,
        )
        complete = common == expected and set(left.tips) == set(right.tips)
        accepted = (
            complete
            and maximum <= self.relative_tolerance
            and maximum_path_variation <= self.path_variation_tolerance
        )
        return {
            "axis": left.axis,
            "status": "accepted" if accepted else "uncertain",
            "maximum_change": maximum,
            "relative_changes_by_tip": detail,
            "maximum_path_variation": maximum_path_variation,
            "compared_levels": (left.level, right.level),
            "tip_ids": tuple(sorted(common)),
            "required_tip_ids": tuple(sorted(expected)),
            "complete_tip_set": complete,
        }

    @property
    def status(self) -> str:
        states = [self.axis_status(axis)["status"] for axis in self.axes]
        if self.field_status == "uncertain":
            return "uncertain"
        return (
            "accepted" if states and all(item == "accepted" for item in states) else "uncertain"
        )

    @property
    def field_status(self) -> str:
        """Distinguish generic tip-only studies from evaluated field quality."""
        if all(case.field_accepted is None for case in self.cases):
            return "not_evaluated"
        if all(case.field_accepted is True for case in self.cases):
            return "accepted"
        return "uncertain"

    def summary(self) -> dict[str, object]:
        return {
            "kind": "xdem_multi_axis_convergence",
            "schema_version": "0.1.0",
            "status": self.status,
            "field_status": self.field_status,
            "relative_tolerance": self.relative_tolerance,
            "path_variation_tolerance": self.path_variation_tolerance,
            "required_tip_ids": self.required_tip_ids,
            "axes": [self.axis_status(axis) for axis in self.axes],
            "cases": [case.summary() for case in self.cases],
            "metadata": dict(self.metadata),
        }

    def write(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.summary(), indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        return output


def convergence_case(axis: str, level: str, controls, outcome, *, assessment=None) -> XDEMConvergenceCase:
    """Reduce one heavy training outcome to small immutable evidence."""

    tips = {
        item.tip_id: {
            "k_i": float(item.k_i),
            "k_ii": float(item.k_ii),
            "j_integral": float(item.j_integral),
            "path_variation": float(item.path_variation),
        }
        for item in outcome.stress_intensity.reports
    }
    if len(tips) != len(outcome.stress_intensity.reports):
        raise ValueError("Duplicate tip identity in convergence evidence.")
    evidence = dict(controls)
    if assessment is not None:
        evidence["field_assessment"] = assessment
    if getattr(outcome, "quadrature_topology", None):
        evidence["training_grid"] = outcome.quadrature_topology["training"]["fingerprint"]
    return XDEMConvergenceCase(
        axis=str(axis),
        level=str(level),
        controls=evidence,
        metrics={name: float(value) for name, value in outcome.metrics.items()},
        tips=tips,
        field_accepted=None if assessment is None else assessment["accepted"],
    )


def run_convergence_slices(
    slices: Mapping[str, tuple[tuple[str, Mapping[str, object]], ...]],
    *,
    runner: Callable[[Mapping[str, object]], object],
    assess: Callable[[object], Mapping[str, object]] | None = None,
    relative_tolerance: float = 0.08,
    path_variation_tolerance: float = 0.08,
    required_tip_ids: tuple[str, ...] = (),
    metadata: Mapping[str, object] | None = None,
) -> XDEMMultiAxisConvergenceReport:
    """Run one-factor slices sequentially and discard heavy models promptly.

    ``runner`` owns how controls map to a provider invocation.  Only scalar
    metrics and per-tip reports survive each case, keeping memory approximately
    constant even when network, quadrature, seed, and integration-ring axes are
    audited together.
    """

    records = []
    for axis, levels in slices.items():
        levels = tuple(levels)
        if not levels:
            raise ValueError(f"Empty convergence axis: {axis}.")
        for level, controls in levels:
            outcome = runner(dict(controls))
            assessment = None if assess is None else assess(outcome)
            records.append(convergence_case(axis, level, controls, outcome, assessment=assessment))
            del outcome
            gc.collect()
    report = XDEMMultiAxisConvergenceReport(
        tuple(records),
        relative_tolerance=float(relative_tolerance),
        path_variation_tolerance=float(path_variation_tolerance),
        required_tip_ids=tuple(required_tip_ids),
        metadata=metadata or {},
    )
    return report


def run_finite_domain_convergence(
    spec,
    options,
    *,
    network_layers=((32, 32), (48, 48, 48)),
    integration_counts=(2048, 4096),
    seeds=(2026, 2027),
    quadrature_variants=(),
    ring_resolutions=((20, 80), (32, 128)),
    relative_tolerance: float = 0.08,
    path_variation_tolerance: float = 0.08,
    output: str | Path | None = None,
) -> XDEMMultiAxisConvergenceReport:
    """Run four XDEM axes and optional deterministic grid rotations sequentially.

    The routine intentionally avoids case-level concurrency. One network is
    trained, reduced to immutable scalar/tip evidence, deleted, and collected
    before the next case starts. Campaign-level parallelism can be layered on
    later with an explicit memory budget.
    """

    from ._quality import assess_field
    from .finite_domain import finite_domain_spec
    from .finite_domain_solver import problem_from_spec, train_finite_domain

    problem = problem_from_spec(spec)
    boundary_count = next(item.count for item in spec.sampling if item.on == "boundary")
    jobs: dict[tuple[str, str], tuple[object, object, dict[str, object]]] = {}
    slices: dict[str, tuple[tuple[str, Mapping[str, object]], ...]] = {}

    def register(axis, levels):
        records = []
        for label, controls, selected_spec, selected_options, tip_options in levels:
            key = (str(axis), str(label))
            jobs[key] = (selected_spec, selected_options, tip_options)
            records.append((str(label), {"axis": str(axis), **dict(controls)}))
        slices[str(axis)] = tuple(records)

    register(
        "network",
        (
            (
                "x".join(str(width) for width in layers),
                {"hidden_layers": tuple(layers)},
                spec,
                replace(options, hidden_layers=tuple(layers)),
                {},
            )
            for layers in network_layers
        ),
    )
    register(
        "integration",
        (
            (
                str(count),
                {"domain_samples": int(count)},
                finite_domain_spec(
                    problem,
                    domain_samples=int(count),
                    boundary_samples=boundary_count,
                    quadrature_variant=spec.integration.training.seed - 2026,
                ),
                options,
                {},
            )
            for count in integration_counts
        ),
    )
    if quadrature_variants:
        register(
            "quadrature",
            (
                (
                    str(variant),
                    {"quadrature_variant": variant},
                    finite_domain_spec(
                        problem,
                        domain_samples=spec.integration.training.count,
                        boundary_samples=boundary_count,
                        quadrature_variant=variant,
                    ),
                    options,
                    {},
                )
                for variant in quadrature_variants
            ),
        )
    register(
        "seed",
        (
            (
                str(seed),
                {"seed": int(seed)},
                spec,
                replace(options, seed=int(seed)),
                {},
            )
            for seed in seeds
        ),
    )
    register(
        "rings",
        (
            (
                f"{int(radial)}x{int(angular)}",
                {"radial_count": int(radial), "angular_count": int(angular)},
                spec,
                options,
                {"radial_count": int(radial), "angular_count": int(angular)},
            )
            for radial, angular in ring_resolutions
        ),
    )

    def runner(controls):
        key = (str(controls["axis"]), _level_for_controls(slices, controls))
        selected_spec, selected_options, tip_options = jobs[key]
        return train_finite_domain(
            selected_spec,
            selected_options,
            tip_plan_options=tip_options,
        )

    report = run_convergence_slices(
        slices,
        runner=runner,
        assess=lambda outcome: assess_field(problem, outcome),
        relative_tolerance=relative_tolerance,
        path_variation_tolerance=path_variation_tolerance,
        required_tip_ids=problem.active_tip_ids,
        metadata={
            "problem": problem.name,
            "scientific_fingerprint": problem.fingerprint,
            "execution_policy": "sequential_memory_bounded",
        },
    )
    if output is not None:
        report.write(output)
    return report


def _level_for_controls(slices, controls) -> str:
    axis = str(controls["axis"])
    for level, expected in slices[axis]:
        if dict(expected) == dict(controls):
            return str(level)
    raise KeyError(f"Unknown convergence controls for axis {axis!r}.")


__all__ = [
    "XDEMConvergenceCase",
    "XDEMMultiAxisConvergenceReport",
    "convergence_case",
    "run_convergence_slices",
    "run_finite_domain_convergence",
]
