"""Dimensionless operator checks: never pool metres with pascals."""

import numpy as np

from .api import _real_array


def _relative(predicted, reference, axis=None):
    magnitude = np.linalg.norm(reference, axis=axis)
    residual = np.linalg.norm(predicted - reference, axis=axis)
    if np.any((magnitude == 0) & (residual != 0)):
        raise ValueError("Relative L2 is undefined for a nonzero prediction against zero.")
    error = residual / np.where(magnitude == 0, 1.0, magnitude)
    if not np.all(np.isfinite(error)):
        raise ValueError("Non-finite relative L2.")
    return error


def field_errors(predictions, references, prefix, *, per_case):
    """Report worst field globally and, where requested, within each case."""
    if not references or set(predictions) != set(references):
        raise ValueError("Predictions must match reference field names.")
    metrics = {}
    global_errors = []
    cases = []
    for name, values in references.items():
        reference = _real_array(values, name)
        predicted = _real_array(predictions[name], name)
        if predicted.shape != reference.shape or not reference.size or not reference.ndim:
            raise ValueError(f"Invalid field dimensions for {name}.")
        error = float(_relative(predicted, reference))
        metrics[f"{prefix}_{name}_relative_l2_error"] = error
        global_errors.append(error)
        if per_case:
            shape = (len(reference), -1)
            errors = _relative(predicted.reshape(shape), reference.reshape(shape), axis=1)
            metrics[f"{prefix}_{name}_maximum_case_relative_l2_error"] = float(errors.max())
            metrics[f"{prefix}_{name}_median_case_relative_l2_error"] = float(np.median(errors))
            cases.append(errors)
    metrics[f"{prefix}_relative_l2_error"] = max(global_errors)
    if per_case:
        worst = np.max(cases, axis=0)
        metrics[f"{prefix}_maximum_case_relative_l2_error"] = float(worst.max())
        metrics[f"{prefix}_median_case_relative_l2_error"] = float(np.median(worst))
        metrics[f"{prefix}_p95_case_relative_l2_error"] = float(np.percentile(worst, 95))
    return metrics
