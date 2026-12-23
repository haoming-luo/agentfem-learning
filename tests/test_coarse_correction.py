"""Independent regression and linked-probe tests; no solver required."""

from dataclasses import replace

import numpy as np
import pytest
from agentfem import datasets, learning

from agentfem_learning.neural_operators import CoarseFieldCorrector, paired_field_differences
from agentfem_learning.reduced import KernelFieldRegressor


def fields(x, fine=False):
    def channel(name, role, unit, count):
        return learning.FieldEncoding(
            name=name,
            role=role,
            unit=unit,
            shape=(count, 2),
            representation="point_samples",
            mesh_policy="registered_mesh_family",
        )

    x = np.asarray(x, dtype=float)
    force = np.ones((len(x), 1, 2))
    stress = np.stack((x, x**2), axis=1)[:, None]
    u = np.concatenate([stress, stress + 1], axis=1)
    return datasets.ScientificFieldDataset(
        case_ids=tuple(f"{fine}:{v}" for v in x),
        encodings=(
            channel("force", "input", "N", 1),
            channel("s", "output", "Pa", 1),
            channel("u", "output", "m", 2),
        ),
        fields={"force": force, "s": stress + 3 * fine, "u": u + fine * x[:, None, None]},
        parameters={"radius": x},
        coordinates={"xy": np.tile(np.eye(2), (len(x), 1, 1))},
        metadata={
            "family": "coupon",
            "coordinate_unit": "m",
            "parameter_units": {"radius": "m"},
        },
    )


def model(coarse, fine, **kwargs):
    return CoarseFieldCorrector.fit(
        coarse,
        fine,
        **{
            "feature": "s",
            "scale": 2.0,
            "rank": 2,
            "length_scale": 0.5,
            "regularization": 1e-7,
            "assumption": "matching two probes, same BC",
            **kwargs,
        },
    )


def test_paired_alignment_and_query_order(tmp_path):
    low = fields([1.0, 2.0, 3.0, 4.0])
    high = fields([3.0, 1.0, 2.0], True)
    fit = model(low, high)
    ids = fit.summary()
    assert ids["requires_coarse_solution"] is True
    assert ids["fit"]["training_count"] == 3
    assert ids["basis"]["rank"] == 2
    assert model(low, high, scale=3).summary()["fingerprint"] != ids["fingerprint"]
    query = fields([2.0, 3.0, 1.0])
    truth = fields([2.0, 3.0, 1.0], True)
    result = fit(query)
    for key in ("s", "u"):
        np.testing.assert_allclose(result[key], truth.fields[key], atol=1e-6)
    restored = datasets.ScientificFieldDataset.read(query.write(tmp_path))
    np.testing.assert_allclose(fit(restored)["s"], result["s"])
    weights = fit.label_weights(restored)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    for key in ("s", "u"):
        residual = high.fields[key] - low.fields[key][[2, 0, 1]]
        np.testing.assert_allclose(
            result[key] - query.fields[key], np.tensordot(weights, residual, axes=1)
        )
    high.fields["s"][:] = 0.0
    low.fields["u"][:] = 0.0
    assert fit.summary() == ids
    np.testing.assert_allclose(fit(query)["u"], result["u"])


def test_coarse_solver_and_layout_must_be_stable():
    base = fields([1.0, 2.0, 3.0, 4.0])
    high = fields([3.0, 1.0, 2.0], True)
    meta = {
        **base.metadata,
        "campaign_scientific_inputs": {"complete": True, "fingerprint": "one"},
    }
    low = replace(base, metadata=meta)
    fit = model(low, high)
    for metadata in (
        base.metadata,
        {**meta, "family": "other"},
        {**meta, "coordinate_unit": "mm"},
        {**meta, "campaign_scientific_inputs": {"complete": False}},
        {**meta, "campaign_scientific_inputs": {"complete": True, "fingerprint": "two"}},
    ):
        with pytest.raises(ValueError):
            fit(replace(low, metadata=metadata))
    with pytest.raises(ValueError, match="layout"):
        fit(replace(low, coordinates={"xy": low.coordinates["xy"][:, :1]}))
    with pytest.raises(ValueError, match="Masked"):
        fit(replace(low, masks={"s": np.ones((4, 2), dtype=bool)}))
    for value in ("mm", None):
        bad = replace(high, metadata={**high.metadata, "parameter_units": {"radius": value}})
        with pytest.raises(ValueError, match="units"):
            paired_field_differences(low, bad, assumption="numbers are identical")
    with pytest.raises(ValueError, match="output"):
        model(low, high, feature="force")
    with pytest.raises(ValueError, match="scale"):
        model(low, high, scale=-1.0)


def test_kernel_multioutput_matches_explicit_scalar_solves():
    x = np.array([[0.0, 1], [1.0, 2], [2.0, 3], [3.0, 1.0]])
    query = np.array([[0.2, 1], [1.0, 0.3]])
    outputs = {"a": x**2, "b": x[:, None, :] + 2}

    def k(z):
        return np.exp(-2 * np.sum((z[:, None] - x[None]) ** 2, axis=-1))

    ridge = 1e-7
    fit = KernelFieldRegressor.fit(x, outputs, length_scale=0.5, regularization=ridge)
    pred = fit(query)
    weights = fit.label_weights(query)
    assert weights.shape == (2, 4)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    for name, values in outputs.items():
        np.testing.assert_allclose(pred[name], np.tensordot(weights, values, axes=1))
        y = values.reshape(len(x), -1)
        expected = np.stack(
            [
                k(query) @ np.linalg.solve(k(x) + ridge * np.eye(len(x)), v - v.mean())
                + v.mean()
                for v in y.T
            ],
            axis=1,
        )
        np.testing.assert_allclose(pred[name].reshape(len(query), -1), expected)
    x[:] = 0.0
    outputs["a"][:] = 0.0
    np.testing.assert_allclose(fit(query)["a"], pred["a"])
    with pytest.raises(ValueError, match="shape"):
        fit(query[:, :1])


@pytest.mark.parametrize(
    "x,y,length,reg",
    [
        ([[1], [1]], [[1], [2]], 0.5, 1e-7),
        ([[1], [2]], [[1], [2]], 0.0, 1e-7),
        ([[1], [2]], [[1], [2]], True, 1e-7),
        ([[1], [2]], [[1], [2]], 0.5, np.nan),
        ([[1], [2]], [[1], [2]], 0.5, 0.0),
        ([[1], [2]], [[1], [2]], 1e10, 1e-14),
        ([[1], [2]], [[1], [np.nan]], 0.5, 1e-7),
        ([[1], [2]], [[1]], 0.5, 1e-7),
        ([[1], [2]], [[1], [2j]], 0.5, 1e-7),
        ([1, 2], [[1], [2]], 0.5, 1e-7),
    ],
)
def test_no_invalid_fit(x, y, length, reg):
    with pytest.raises(ValueError):
        KernelFieldRegressor.fit(x, {"value": y}, length_scale=length, regularization=reg)
