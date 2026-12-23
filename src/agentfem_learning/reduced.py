# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Small reduced-order baselines for aligned, already scaled field snapshots."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


def _array(data):
    a = np.asarray(data)
    if np.ma.isMaskedArray(data) or a.dtype.kind not in "iuf" or not a.size:
        raise ValueError("Provide nonempty, real arrays without masks.")
    x = np.asarray(a, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite interpolation input.")
    return x


def _readonly(x):
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


def _kernel(a, b, scale):
    return np.exp(-0.5 * ((a[:, None] - b[None, :]) / scale) ** 2)


def _gaussian(left, right, length):
    # Avoid an (n_queries, n_designs, n_features) allocation for field inputs.
    values = np.empty((len(left), len(right)))
    with np.errstate(over="ignore", invalid="ignore"):
        for i, row in enumerate(left):
            values[i] = np.exp(-0.5 * np.sum(((right - row) / length) ** 2, axis=1))
    if not np.isfinite(values).all():
        raise ValueError("Non-finite Gaussian kernel.")
    return values


@dataclass(frozen=True, eq=False)
class KernelFieldRegressor:
    """Centred multi-output Gaussian ridge baseline for small registered designs.

    Features are dimensionless vectors supplied by the project. No extrapolation
    or physical accuracy check is implied: use a separate deployment policy.
    """

    _design: np.ndarray
    _coefficients: np.ndarray
    _means: Mapping[str, np.ndarray]
    _length: float
    _regularization: float
    _fingerprint: str

    @classmethod
    def fit(cls, features, outputs, *, length_scale, regularization):
        from agentfem.provenance import scientific_input_manifest

        x = _array(features)
        if x.ndim != 2 or len(x) < 2 or len(np.unique(x, axis=0)) != len(x):
            raise ValueError("Require distinct feature vectors for at least two designs.")
        if not isinstance(outputs, Mapping) or not outputs:
            raise ValueError("Require named output fields.")
        for scalar in (length_scale, regularization):
            if (
                isinstance(scalar, (bool, np.bool_))
                or not isinstance(scalar, (int, float, np.integer, np.floating))
                or not np.isfinite(float(scalar))
                or scalar <= 0
            ):
                raise ValueError("Length scale and regularization must be finite and positive.")
        length, ridge = float(length_scale), float(regularization)
        means, arrays = {}, {}
        for key, value in outputs.items():
            if not isinstance(key, str) or not key.strip() or key != key.strip():
                raise ValueError("Expected nonempty trimmed field names.")
            y = _array(value)
            if y.ndim < 2 or len(y) != len(x):
                raise ValueError("Expected aligned fields with a leading design axis.")
            means[key] = _readonly(y.mean(axis=0))
            arrays[key] = y
        centred = np.concatenate(
            [(y - means[k]).reshape(len(x), -1) for k, y in arrays.items()], axis=1
        )
        gram = _gaussian(x, x, length) + ridge * np.eye(len(x))
        if np.linalg.cond(gram) > 1 / np.sqrt(np.finfo(float).eps):
            raise ValueError("Ill-conditioned regularized Gaussian kernel.")
        coefficients = np.linalg.solve(gram, centred)
        if not np.isfinite(coefficients).all():
            raise ValueError("Non-finite Gaussian kernel coefficients.")
        identity = scientific_input_manifest(
            {"features": x, "fields": arrays, "length": length, "ridge": ridge},
            label="centred-gaussian-ridge.v1",
        )
        if not identity["complete"]:
            raise ValueError("Incomplete Gaussian field model identity.")
        return cls(
            _readonly(x),
            _readonly(coefficients),
            MappingProxyType(means),
            length,
            ridge,
            identity["fingerprint"],
        )

    def _query_kernel(self, features):
        x = _array(features)
        if x.ndim != 2 or x.shape[1] != self._design.shape[1]:
            raise ValueError("Query feature shape differs from training.")
        return _gaussian(x, self._design, self._length)

    def label_weights(self, features):
        """Signed sensitivities to training labels with **fixed** features.

        Returns (queries, training cases), including the derivative of the
        training mean. The row 1-norm measures amplification of bounded label
        perturbations. It is not an uncertainty estimate or a bound on
        physical error. This optional audit re-solves a small dense system.
        """
        kernel = self._query_kernel(features)
        x = self._design
        gram = _gaussian(x, x, self._length) + self._regularization * np.eye(len(x))
        weights = np.linalg.solve(gram.T, kernel.T).T
        weights += (1.0 - weights.sum(axis=1, keepdims=True)) / len(x)
        if not np.isfinite(weights).all():
            raise ValueError("Non-finite label sensitivities.")
        return weights

    def __call__(self, features):
        values = self._query_kernel(features) @ self._coefficients
        fields = {}
        offset = 0
        for name, mean in self._means.items():
            shift = values[:, offset : offset + mean.size].reshape((len(values), *mean.shape))
            fields[name] = mean + shift
            if not np.isfinite(fields[name]).all():
                raise ValueError("Non-finite field prediction.")
            offset += mean.size
        return fields

    def summary(self):
        return {
            "kind": "centred_gaussian_ridge",
            "fingerprint": self._fingerprint,
            "training_count": len(self._design),
            "feature_count": self._design.shape[1],
            "field_shapes": {k: list(v.shape) for k, v in self._means.items()},
            "length_scale": self._length,
            "regularization": self._regularization,
        }


@dataclass(frozen=True, eq=False)
class PODBasis:
    """An affine decoder for arbitrary batched, aligned real fields.

    Train only on the fitting partition. The spatial metric is Euclidean;
    convert physical units and choose a common layout *before* fitting.
    A coefficient model must retain this exact basis, not just its rank.
    """

    mean: np.ndarray
    basis: np.ndarray
    _retained: float
    _fingerprint: str

    @classmethod
    def fit(cls, fields, *, rank):
        from agentfem.provenance import scientific_input_manifest

        y = _array(fields)
        if y.ndim < 2 or len(y) < 2:
            raise ValueError("Require at least two fields with a leading case axis.")
        if (
            isinstance(rank, (bool, np.bool_))
            or not isinstance(rank, (int, np.integer))
            or rank < 1
        ):
            raise ValueError("POD rank must be a positive integer.")
        with np.errstate(over="ignore", invalid="ignore"):
            mean = y.mean(axis=0)
            matrix = (y - mean).reshape(len(y), -1)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite centred snapshots.")
        _, s, basis = np.linalg.svd(matrix, full_matrices=False)
        if not np.isfinite(s).all() or not np.isfinite(basis).all():
            raise ValueError("Non-finite decomposition.")
        available = int(np.sum(s > np.finfo(float).eps * max(matrix.shape) * s[0]))
        if rank > available:
            raise ValueError(f"Requested more than {available} resolvable POD modes.")
        basis = basis[:rank]
        energy = (s / s[0]) ** 2
        fraction = float(energy[:rank].sum() / energy.sum())
        # Singular vectors can differ in orientation across decompositions.
        # Identical training data alone do not identify a coefficient decoder.
        identity = scientific_input_manifest(
            {"mean": mean, "basis": basis}, label="euclidean-pod-basis.v1"
        )
        if not identity["complete"]:
            raise ValueError("Incomplete POD basis identity.")
        return cls(_readonly(mean), _readonly(basis), fraction, identity["fingerprint"])

    @property
    def fingerprint(self):
        return self._fingerprint

    def encode(self, fields):
        """Project a batch onto the fitted basis; preserve case order."""
        y = _array(fields)
        if y.shape[1:] != self.mean.shape:
            raise ValueError(f"Expected fields of shape (cases, {self.mean.shape}).")
        coeff = (y - self.mean).reshape(len(y), -1) @ self.basis.T
        if not np.isfinite(coeff).all():
            raise ValueError("Non-finite modal coefficients.")
        return coeff

    def decode(self, coefficients):
        """Reconstruct in the original shape, adding the training mean once."""
        coeff = _array(coefficients)
        if coeff.ndim != 2 or coeff.shape[1] != len(self.basis):
            raise ValueError("Expected a (cases, rank) coefficient matrix.")
        out = (coeff @ self.basis).reshape((len(coeff), *self.mean.shape)) + self.mean
        if not np.isfinite(out).all():
            raise ValueError("Non-finite reconstructed field.")
        return out

    def summary(self):
        return {
            "fingerprint": self.fingerprint,
            "metric": "euclidean",
            "rank": len(self.basis),
            "retained_fraction": self._retained,
            "field_shape": list(self.mean.shape),
        }


@dataclass(frozen=True, eq=False)
class PODInterpolator:
    """Centred Euclidean POD for one continuous parameter on a fixed layout.

    This reference baseline uses one scalar per sample and real aligned
    snapshots with a leading sample axis. By default, interpolate modal
    coefficients piecewise linearly. A positive length scale in the input
    units chooses Gaussian RBF interpolation. Never extrapolate or silently
    regularize an ill-conditioned kernel. No weighted L2 claim.
    """

    parameters: np.ndarray
    space: PODBasis
    _weights: np.ndarray
    _revision: str
    _scale: float | None

    @property
    def mean(self):
        return self.space.mean

    @property
    def basis(self):
        return self.space.basis

    @classmethod
    def fit(cls, parameters, fields, *, rank, length_scale=None):
        from agentfem.provenance import scientific_input_manifest

        x, y = _array(parameters), _array(fields)
        if x.ndim != 1 or y.ndim < 2 or len(x) != len(y) or len(x) < 2:
            raise ValueError("Use one scalar and one aligned field per case.")
        if len(np.unique(x)) != len(x):
            raise ValueError("Duplicate training parameters.")
        if length_scale is not None:
            if (
                isinstance(length_scale, (bool, np.bool_))
                or not np.isscalar(length_scale)
                or not isinstance(length_scale, (int, float, np.integer, np.floating))
                or not np.isfinite(length_scale)
                or length_scale <= 0
            ):
                raise ValueError("Expected a finite positive Gaussian length scale.")
            length_scale = float(length_scale)
        order = np.argsort(x)
        x, y = x[order], y[order]
        space = PODBasis.fit(y, rank=rank)
        weights = space.encode(y)
        if length_scale is not None:
            gram = _kernel(x, x, length_scale)
            if np.linalg.cond(gram) > 1 / np.sqrt(np.finfo(float).eps):
                raise ValueError("Ill-conditioned Gaussian interpolation matrix.")
            weights = np.linalg.solve(gram, weights)
        if not np.isfinite(weights).all():
            raise ValueError("Non-finite interpolation coefficients.")
        identity = scientific_input_manifest(
            {"parameters": x, "fields": y, "rank": int(rank), "length_scale": length_scale},
            label="centred-pod-interpolation.v1",
        )
        if not identity["complete"]:
            raise ValueError("Incomplete POD data provenance.")
        return cls(
            _readonly(x),
            space,
            _readonly(weights),
            identity["fingerprint"],
            length_scale,
        )

    def __call__(self, parameters):
        x = _array(parameters)
        p = self.parameters
        if x.ndim != 1 or np.any((x < p[0]) | (x > p[-1])):
            raise ValueError("Require a vector without parameters outside the fitted interval.")
        if self._scale is None:
            i = np.clip(np.searchsorted(p, x), 1, len(p) - 1)
            w = ((x - p[i - 1]) / (p[i] - p[i - 1]))[:, None]
            coeff = self._weights[i - 1] * (1 - w) + self._weights[i] * w
        else:
            coeff = _kernel(x, p, self._scale) @ self._weights
        return self.space.decode(coeff)

    def summary(self):
        """Describe the recipe; use an external physical contract for units and layout."""
        return {
            "revision": self._revision,
            "rank": len(self.basis),
            "retained_fraction": self.space.summary()["retained_fraction"],
            "basis_id": self.space.fingerprint,
            "cases": len(self.parameters),
            "interpolation": "linear" if self._scale is None else "gaussian",
            "length_scale": self._scale,
            "field_shape": list(self.mean.shape),
            "range": [float(self.parameters[0]), float(self.parameters[-1])],
        }
