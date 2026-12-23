"""Audit what an operator actually sees, after normalization and dtype conversion."""

from hashlib import sha256

import numpy as np


def require_operator_precision(dtype):
    """Do not silently run a double request through single-precision spectral layers."""
    if dtype == "float64":
        raise NotImplementedError(
            "The NeuralOperator provider does not support end-to-end float64: "
            "spectral layers use complex64. Select dtype='float32' explicitly "
            "and verify accuracy, or use a different provider."
        )
    if dtype != "float32":
        raise ValueError(f"Unsupported operator precision: {dtype!r}.")


def as_model_values(values, dtype, label):
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(values, dtype=dtype)
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite {label} at operator precision {dtype}.")
    return array


def _encode(digest, values):
    array = np.ascontiguousarray(values)
    digest.update(str(array.shape).encode("ascii"))
    # Signed zero is immaterial to field or coordinate identity.
    digest.update((array + 0.0).tobytes())


def _ordered_cloud(raw, dtype, label, features=None):
    points = as_model_values(raw, dtype, label)
    columns = points if features is None else np.column_stack((points, features))
    order = np.lexsort(columns.T[::-1])
    # Exact repeated probes were already audited for conflicting labels.
    # A newly coincident pair is a loss of geometric resolution, even when
    # the two evaluated labels happen to agree.
    ordered = points[order]
    same = np.all(ordered[1:] == ordered[:-1], axis=1)
    if same.any() and np.any(raw[order[1:][same]] != raw[order[:-1][same]]):
        raise ValueError(f"Distinct {label} collapse at operator precision {dtype}.")
    return columns[order]


def check_query_resolution(clouds, dtype, label):
    """Reject newly collocated locations before graph construction at inference."""
    for cloud in clouds:
        _ordered_cloud(cloud, dtype, label)


class PrecisionAudit:
    """A second identity check, retaining only per-case digests between splits."""

    def __init__(self, dtype):
        self.dtype = dtype
        self._seen = {}
        self._counts = {}

    def add(self, split, audit, features, *, nodes=None, queries=None):
        if len(features) != audit.case_count or (nodes is None) != (queries is None):
            raise ValueError("Misaligned precision audit inputs.")
        identities = set()
        for index, raw_key in enumerate(audit.input_fingerprints):
            values = as_model_values(features[index], self.dtype, "normalized inputs")
            digest = sha256()
            if nodes is None:
                _encode(digest, values)
            else:
                _encode(digest, _ordered_cloud(nodes[index], self.dtype, "nodes", values))
                _encode(digest, _ordered_cloud(queries[index], self.dtype, "queries"))
            key = digest.digest()
            previous, original = self._seen.setdefault(key, (split, raw_key))
            if previous != split or original != raw_key:
                raise ValueError(
                    f"Operator input collision after normalization at {self.dtype} "
                    f"({previous} and {split}, case index {index}). "
                    "Review replicas, rescale inputs or use a higher-precision provider."
                )
            identities.add(key)
        self._counts[split] = len(identities)

    def summary(self):
        return {
            "dtype": self.dtype,
            "identity": "normalized model inputs at requested precision",
            "unique_inputs": dict(self._counts),
        }
