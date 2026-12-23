# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""No framework required for the declaration or negative controls."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from agentfem import learning, provenance

from agentfem_learning.neural_operators.deployment import DeployedOperator

pytestmark = pytest.mark.skipif(
    not hasattr(learning, "FieldSignature"), reason="Needs the field review core"
)
OPTIONS = {"boundary_encoding": "dirichlet", "domain_revision": "domain:1"}


@pytest.mark.parametrize("shared", [False, True])
def test_explicit_single_case_batches_are_distinct_and_never_selected_implicitly(shared):
    op, sig, x = problem(shared=shared)
    native = op.bind(sig, **OPTIONS)
    single = op.bind(sig, **OPTIONS, batching="single")
    assert native.model_id == op.bind(sig, **OPTIONS, batching="native").model_id
    assert single.model_id != native.model_id
    expected = native(x)["y0"]
    raw = op._predictor.predict
    scratch = np.empty_like(expected[:1])

    def different_kernel(**kw):
        result = raw(**kw)
        if len(result["y0"]) == 1:
            scratch[:] = result["y0"]
            return {"y0": scratch}
        return {"y0": result["y0"] * 0.999}

    op._predictor.predict = different_kernel
    assert not native.check(x)["compatible"]
    assert single.check(x)["compatible"]
    np.testing.assert_array_equal(single(x)["y0"], expected)
    for mode in (None, True, "auto", "single "):
        with pytest.raises(ValueError, match="batching"):
            op.bind(sig, **OPTIONS, batching=mode)


def test_single_blocks_outside_batch_before_first_call_and_checks_each_shape():
    op, sig, x = problem()
    seen = []

    def invalid(**kw):
        seen.append(kw["parameters"]["a"].item())
        return {"y0": np.zeros((1, 1, 4 if len(seen) == 1 else 3))}

    op._predictor.predict = invalid
    single = op.bind(sig, **OPTIONS, batching="single")
    with pytest.raises(ValueError):
        single(dict(x, a=np.array([1.0, -1.0])))
    assert not seen
    with pytest.raises(ValueError, match="shape"):
        single(x)
    assert seen == [1.0, 2.0]


def problem(*, shared=False):
    q = 3 if shared else 4
    point = {"representation": "point_samples", "mesh_policy": "registered_mesh_family"}
    source = learning.FieldEncoding("x0", "input", "Pa", shape=(1, 3), **point)
    result = learning.FieldEncoding(
        "y0", "output", "m", shape=(1, 3), metadata={"recovery": ["project", "sample"]}, **point
    )
    spec = learning.NeuralOperatorSpec(
        architecture="gino",
        boundary_encoding="dirichlet",
        inputs=(source,),
        outputs=(result,),
        parameter_inputs=("a",),
        required_checks=("held_out_field_error", "geometry_transfer", "output_query_transfer"),
    ).summary()
    coord = {"coordinate_system": "cartesian", "coordinate_unit": "m"}
    record = {
        "specification": spec,
        "dataset_fingerprint": "data",
        "data_quality": {
            "source_contract": {
                "dataset_fingerprint": "data",
                "parameter_units": {"a": "s"},
                "specification_fingerprint": provenance.content_fingerprint(spec),
                **coord,
            }
        },
        "geometry_configuration": dict(
            coord,
            coordinate_dimension=2,
            input_geometry="nodes",
            output_queries="nodes" if shared else "queries",
        ),
        "parameter_names": ("a",),
        "parameter_shapes": {"a": ()},
    }
    clouds = {"nodes": 3, **({} if shared else {"queries": 4})}
    signature = learning.FieldSignature(
        layout="beam-v1",
        inputs=(
            source,
            learning.FieldEncoding("a", "condition", "s", shape=()),
            *(
                learning.FieldEncoding(
                    name,
                    "coordinate",
                    "m",
                    components=("x", "y"),
                    shape=(2, n),
                    metadata={"coordinate_system": "cartesian"},
                    **point,
                )
                for name, n in clouds.items()
            ),
        ),
        outputs=(replace(result, shape=(1, q)),),
        output_bounds={"y0": (0.0, 2.0)},
    )

    def predict(fields, *, parameters, input_geometry, output_queries):
        assert input_geometry.shape[1:] == (3, 2) and output_queries.shape[1:] == (q, 2)
        return {
            "y0": parameters["a"][:, None, None]
            * fields["x0"].mean(axis=2, keepdims=True)
            * output_queries[:, :, 0][:, None, :]
        }

    raw = SimpleNamespace(
        record=record, device="cpu", predict=predict, input_names=("x0",), output_names=("y0",)
    )
    request = {
        "x0": np.ones((2, 1, 3)),
        "a": np.array([1.0, 2.0]),
        **{
            name: np.stack([np.linspace([0.0, 1.0], [1.0, 0.0], n).T] * 2)
            for name, n in clouds.items()
        },
    }
    return (
        DeployedOperator(raw, "seal", lambda q: bool(np.all(q["parameters"]["a"] > 0))),
        signature,
        request,
    )


@pytest.mark.parametrize("shared", [False, True])
def test_native_mapping_and_no_repair(shared):
    op, sign, x = problem(shared=shared)
    model = op.bind(sign, **OPTIONS)
    assert model.check(x)["compatible"]
    assert model(x)["y0"][:, 0, -1].tolist() == [1.0, 2.0]
    assert replace(op, seal_id="other").bind(sign, **OPTIONS).model_id != model.model_id
    assert op.bind(sign, **dict(OPTIONS, domain_revision="other")).model_id != model.model_id
    assert op._predictor.record["specification"]["outputs"][0]["shape"] == (1, 3)
    with pytest.raises(ValueError, match="Duplicate"):
        model(dict(x, nodes=np.zeros_like(x["nodes"])))
    with pytest.raises(ValueError, match="Real"):
        model(dict(x, a=x["a"].astype(complex)))
    with pytest.raises(learning.OutOfDomainError):
        model(dict(x, a=np.array([0.0, 2.0])))
    with pytest.raises(ValueError, match="upper"):
        model(dict(x, a=np.array([3.0, 2.0])))


def test_no_implicit_conversions_or_semantic_aliases():
    op, sig, _ = problem()
    versions = [
        replace(
            sig,
            outputs=(replace(sig.outputs[0], metadata={"recovery": ["sample", "project"]}),),
        ),
        replace(
            sig, inputs=tuple(replace(f, unit="ms") if f.name == "a" else f for f in sig.inputs)
        ),
        replace(
            sig,
            inputs=tuple(
                replace(f, components=("y", "x")) if f.name == "queries" else f
                for f in sig.inputs
            ),
        ),
        replace(sig, inputs=tuple(reversed(sig.inputs))),
    ]
    for other in versions:
        with pytest.raises(ValueError, match="Incompatible"):
            op.bind(other, **OPTIONS)
    for option in ({"domain_revision": " "}, {"boundary_encoding": "traction"}):
        with pytest.raises(ValueError):
            op.bind(sig, **dict(OPTIONS, **option))
    with pytest.raises(ValueError, match="fallback"):
        replace(op, fallback=lambda _: None).bind(sig, **OPTIONS)
    record = op._predictor.record
    spec = record["specification"]
    source = record["data_quality"]["source_contract"]
    spec["required_checks"] = ["held_out_field_error"]
    with pytest.raises(ValueError, match="changed"):
        op.bind(sig, **OPTIONS)
    source["specification_fingerprint"] = provenance.content_fingerprint(spec)
    with pytest.raises(ValueError, match="output_query_transfer"):
        op.bind(sig, **OPTIONS)
    source["coordinate_unit"] = "mm"
    with pytest.raises(ValueError, match="coordinate units"):
        op.bind(sig, **OPTIONS)
    source["parameter_units"]["a"] = None
    with pytest.raises(ValueError, match="explicit units"):
        op.bind(sig, **OPTIONS)
    record["data_quality"].clear()
    with pytest.raises(ValueError, match="training source contract"):
        op.bind(sig, **OPTIONS)
