"""Shared scientific acceptance criteria for a single stationary field."""

from math import isfinite

from .benchmarks import PublishedSIFReference2D

# Stable evidence key, verification claim name, metric, absolute upper bound.
_LIMITS = (
    ("outer_traction", "finite_domain_outer_traction", "relative_outer_traction_error", 0.05),
    ("boundary", "finite_domain_boundary_error", "relative_boundary_error", 0.05),
    (
        "energy_training",
        "finite_domain_training_consistency",
        "training_refinement_energy_gap",
        0.05,
    ),
    ("work_balance", "finite_domain_work_balance", "relative_clapeyron_residual", 0.05),
    (
        "energy_refinement",
        "finite_domain_integration_consistency",
        "validation_refinement_energy_gap",
        0.05,
    ),
    (
        "crack_face_traction",
        "finite_domain_crack_face_traction",
        "relative_crack_face_traction_error",
        0.10,
    ),
    (
        "bulk_equilibrium",
        "finite_domain_bulk_equilibrium",
        "relative_equilibrium_residual",
        0.10,
    ),
    (
        "path_variation",
        "per_tip_path_variation",
        "maximum_stress_intensity_path_variation",
        0.08,
    ),
    (
        "sif_extractor_agreement",
        "sif_extractor_agreement",
        "maximum_sif_extractor_disagreement",
        0.10,
    ),
)


def _traction_work_only(problem):
    return any(c.kind == "traction" and any(c.value) for c in problem.conditions) and all(
        c.kind == "traction"
        or (hasattr(c, "value") and all(v is None or v == 0 for v in c.value))
        for c in problem.conditions
    )


def energy_errors(problem, metrics):
    """Compare integration grids and, when reactions do no work, check 2U = L(u)."""
    train, valid, refined, load = (
        float(metrics[name])
        for name in (
            "training_internal_energy",
            "validation_internal_energy",
            "refined_internal_energy",
            "validation_external_work",
        )
    )
    if not all(map(isfinite, (train, valid, refined, load))) or min(train, valid, refined) < 0:
        raise ValueError("Expected finite work and nonnegative strain energies.")
    errors = {
        "training_refinement_energy_gap": abs(train - refined) / refined
        if refined
        else float(train != 0.0)
    }
    if _traction_work_only(problem):
        scale = max(abs(load), 2 * refined)
        errors["relative_clapeyron_residual"] = (
            abs(load - 2 * refined) / scale if scale else 1.0
        )
    return errors


def field_checks(problem, metrics):
    """Use the same metric names and bounds for training and saved results."""
    summary = problem.metadata.get("reference")
    checks = {}
    for key, claim, metric, limit in _LIMITS:
        if key == "work_balance" and not _traction_work_only(problem):
            continue
        if (
            key in ("energy_refinement", "energy_training", "work_balance")
            and summary is not None
        ):
            limit = 0.03
        if isinstance(metrics[metric], (bool, str)):
            raise TypeError(f"Expected a numeric error for {metric}.")
        actual = float(metrics[metric])
        if not isfinite(actual) or actual < 0:
            raise ValueError(f"Expected a finite nonnegative error for {metric}.")
        checks[key] = {
            "claim": claim,
            "metric": metric,
            "actual": actual,
            "maximum": limit,
            "accepted": actual <= limit,
        }
    return checks


def assess_field(problem, outcome):
    """Use identical gates for the Step and sequential convergence runner."""
    summary = problem.metadata.get("reference")
    checks = field_checks(problem, outcome.metrics)
    benchmark = None
    passes = all(check["accepted"] for check in checks.values())
    if summary is not None:
        reference = PublishedSIFReference2D.from_summary(summary)
        benchmark = reference.compare(
            outcome.stress_intensity, scale=float(problem.metadata["reference_scale"])
        )
        benchmark["solver_quality_checks"] = checks
        if not passes:
            benchmark["status"] = "failed"
        passes = passes and benchmark["status"] == "accepted"
    losses = outcome.losses
    reduced = bool(len(losses) and losses[-1] < losses[0] and all(map(isfinite, losses)))
    return {
        "checks": checks,
        "benchmark": benchmark,
        "loss_reduced": reduced,
        "accepted": passes and reduced,
    }
