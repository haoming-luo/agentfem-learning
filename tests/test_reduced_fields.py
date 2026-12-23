# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from agentfem_learning.reduced import PODBasis, PODInterpolator


def training():
    p = np.linspace(-1.0, 1.0, 10)
    fields = np.stack((p, p * p, 1 - p), axis=1)
    return p, fields


@pytest.mark.parametrize("kind", ["linear", "gaussian"])
def test_interpolation_recovers_training_fields_and_batch_order(kind):
    p, y = training()
    x = p.copy()
    model = PODInterpolator.fit(
        p,
        y,
        rank=2,
        length_scale=0.25 if kind == "gaussian" else None,
    )
    x = x[::-1]
    exact = y[::-1].copy()
    p[:] = 0.0
    y[:] = 100.0
    np.testing.assert_allclose(model(x.copy()), exact, atol=1e-11)
    np.testing.assert_allclose(model(x[:1]), exact[:1], atol=1e-11)
    assert model.summary()["interpolation"] == kind
    assert model.summary()["retained_fraction"] == pytest.approx(1)
    with pytest.raises(ValueError, match="outside"):
        model(np.array([1.01]))


def test_centred_pod_single_mode_scalar_parameter():
    p, y = training()
    linear = np.stack([p, 2 * p + 7], axis=1)
    model = PODInterpolator.fit(p, linear[:, None, :], rank=1)
    np.testing.assert_allclose(model(np.array([0.5])), [[[0.5, 8.0]]])
    assert model.summary()["rank"] == 1
    assert not model.basis.flags.writeable
    assert (
        model.summary()["revision"] != PODInterpolator.fit(p, y, rank=1).summary()["revision"]
    )


@pytest.mark.parametrize(
    "kind",
    [
        "masked",
        "rank",
        "infinite",
        "mismatch",
        "zero",
        "duplicate",
        "complex",
        "length",
        "singular",
    ],
)
def test_invalid_inputs_and_singular_kernel_rejected(kind):
    p, y = training()
    options = {"rank": 1}
    if kind == "masked":
        y = np.ma.masked_array(y, mask=False)
    if kind == "rank":
        options["rank"] = True
    if kind == "infinite":
        p[0] = np.inf
    if kind == "mismatch":
        y = y[:-1]
    if kind == "zero":
        y[:] = 1.0
    if kind == "duplicate":
        p[1] = p[0]
    if kind == "complex":
        y = y + 1j
    if kind == "length":
        options["length_scale"] = -1.0
    if kind == "singular":
        options["length_scale"] = 1e20
    with pytest.raises(ValueError):
        PODInterpolator.fit(p, y, **options)


def test_modal_bridge_preserves_components_order_and_training_mean():
    x, y = training()
    batch = np.stack([y, 7 * y - 1], axis=1)
    space = PODBasis.fit(batch, rank=2)
    interpolator = PODInterpolator.fit(x, batch, rank=2, length_scale=0.25)
    assert space.fingerprint == interpolator.summary()["basis_id"]
    coords = space.encode(batch)
    expected = batch[::-1].copy()
    batch[:] = 0
    np.testing.assert_allclose(space.decode(coords[::-1]), expected, atol=1e-12)
    np.testing.assert_allclose(
        space.decode(np.zeros((1, 2)))[0], expected.mean(axis=0), atol=1e-12
    )
    assert not space.basis.flags.writeable and not space.mean.flags.writeable
    assert PODBasis.fit(expected + 1, rank=2).fingerprint != space.fingerprint
    with pytest.raises(ValueError):
        space.basis.setflags(write=True)


def test_project_unseen_shapes_and_physical_basis_rank():
    _, y = training()
    space = PODBasis.fit(y, rank=1)
    unseen = np.array([[1.7, 2.3, 9.1]])
    residual = unseen - space.decode(space.encode(unseen))
    np.testing.assert_allclose(residual @ space.basis.T, 0.0, atol=1e-12)
    assert 0 < space.summary()["retained_fraction"] < 1
    for bad in [y.T, y[0], y[..., None], y + np.inf, np.ma.array(y), y + 1j]:
        with pytest.raises(ValueError):
            space.encode(bad)
    for bad in [np.zeros((1, 2)), [0], [True], [[float("nan")]], [[1j]]]:
        with pytest.raises(ValueError):
            space.decode(bad)
    with pytest.raises(ValueError):
        PODBasis.fit(y[0], rank=1)
    with pytest.raises(ValueError):
        PODBasis.fit(np.full((3, 2), np.finfo(float).max), rank=1)
