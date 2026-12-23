# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Map a sealed, static operator to a problem-owned field signature."""

from importlib.metadata import PackageNotFoundError, version

import numpy as np
from agentfem import learning, provenance

from ._contracts import check_identity


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None  # Local source tree; do not imply a reviewed binary.


def _coordinate(name, source, dimension, points):
    return learning.FieldEncoding(
        name,
        "coordinate",
        source["coordinate_unit"],
        components=("x", "y", "z")[:dimension],
        representation="point_samples",
        shape=(dimension, points),
        mesh_policy="registered_mesh_family",
        metadata={"coordinate_system": "cartesian"},
    )


def _clouds(record, source, inputs, outputs, signature):
    if any(len(item.shape or ()) != 2 for item in inputs) or any(
        len(item.get("shape") or ()) != 2 for item in outputs
    ):
        raise ValueError("Declare explicit (channel, point) training shapes for GINO binding.")
    geometry = record["geometry_configuration"]
    dimension = geometry["coordinate_dimension"]
    if (
        dimension not in (2, 3)
        or source.get("coordinate_system") != "cartesian"
        or not source.get("coordinate_unit")
        or any(geometry[k] != source[k] for k in ("coordinate_system", "coordinate_unit"))
    ):
        raise ValueError(
            "Expected Cartesian sampling with explicit, matching coordinate units."
        )
    nodes, queries = geometry["input_geometry"], geometry["output_queries"]
    sizes = {item.shape[-1] for item in inputs}
    response_sizes = {item.shape[-1] for item in signature.outputs if len(item.shape) == 2}
    if len(sizes) != 1 or len(response_sizes) != 1:
        raise ValueError("Use aligned point fields with (channel, point) shapes.")
    count, requested = sizes.pop(), response_sizes.pop()
    if nodes == queries and count != requested:
        raise ValueError("Shared coordinates require equal input and output point counts.")
    if any(item["shape"][-1] != requested for item in outputs):
        if geometry.get("output_centering") == "registered":
            raise ValueError("A registered mean has a fixed query set.")
        if "output_query_transfer" not in record["specification"]["required_checks"]:
            raise ValueError(
                "Changed query count requires declared output_query_transfer evidence."
            )
        # A new signature and independent evaluation, never a transferred score.
        for item in outputs:
            item["shape"] = (item["shape"][0], requested)
    return (
        nodes,
        queries,
        tuple(
            _coordinate(name, source, dimension, samples)
            for name, samples in {nodes: count, queries: requested}.items()
        ),
    )


def _declaration(record, signature, boundary_encoding):
    spec = record["specification"]
    source = record["data_quality"].get("source_contract")
    if not source:
        raise ValueError("Field binding requires a training source contract.")
    check_identity(source, spec, record["dataset_fingerprint"])
    if spec["boundary_encoding"] != boundary_encoding or spec["temporal_encoding"] is not None:
        raise ValueError("Use the trained boundary encoding and a static operator.")
    inputs = tuple(learning.FieldEncoding(**item) for item in spec["inputs"])
    outputs = [dict(item) for item in spec["outputs"]]
    names = spec["parameter_inputs"]
    if any(
        record["parameter_shapes"][name] or not source["parameter_units"].get(name)
        for name in names
    ):
        raise ValueError("Use scalar parameters with explicit units for field binding.")
    parameters = tuple(
        learning.FieldEncoding(name, "condition", source["parameter_units"][name], shape=())
        for name in names
    )
    clouds = ()
    nodes = queries = None
    if spec["architecture"] == "gino":
        nodes, queries, clouds = _clouds(record, source, inputs, outputs, signature)
    elif spec["architecture"] not in ("fno", "tfno"):
        raise ValueError("Unsupported operator architecture for field binding.")
    # Layout ID and additional physical bounds are chosen by the problem.
    declaration = learning.FieldSignature(
        inputs=inputs + parameters + clouds,
        outputs=tuple(learning.FieldEncoding(**item) for item in outputs),
        layout=signature.layout,
        output_bounds=signature.output_bounds,
    )
    return declaration, nodes, queries


def _single_cases(predictor, signature, request, count):
    """Fix the case axis at one, retaining every point and parameter."""
    rows = []
    for index in range(count):
        take = slice(index, index + 1)
        case = {
            name: (
                {key: v[take] for key, v in x.items()}
                if name in {"parameters", "fields"}
                else x[take]
            )
            for name, x in request.items()
        }
        # Check and copy now: engines may reuse output buffers between calls.
        rows.append(signature.validate_outputs(predictor.predict(**case), count=1))
    return {k: np.concatenate([row[k] for row in rows], casting="no") for k in rows[0]}


def bind(operator, signature, *, boundary_encoding, domain_revision, batching):
    if not hasattr(learning, "FieldSignature"):
        raise RuntimeError(
            "Field binding requires an AgentFEM build with learning.FieldSignature."
        )
    if not isinstance(signature, learning.FieldSignature):
        raise TypeError("Provide the problem's FieldSignature.")
    if not isinstance(batching, str) or batching not in {"native", "single"}:
        raise ValueError("Choose batching='native' or batching='single'.")
    if operator.fallback is not None:
        raise ValueError("Disable operator fallback; route high-fidelity solves separately.")
    if (
        not isinstance(domain_revision, str)
        or not domain_revision
        or domain_revision != domain_revision.strip()
    ):
        raise ValueError("Provide a nonempty, trimmed domain revision.")
    predictor = operator._predictor
    record = predictor.record
    trained, nodes, queries = _declaration(record, signature, boundary_encoding)
    parameters = tuple(record["parameter_names"])
    revision = provenance.content_fingerprint(
        {
            "schema": "agentfem-learning.bound-operator.v1",
            "training_seal": operator.seal_id,
            **({"batching": batching} if batching != "native" else {}),
            "domain_revision": domain_revision,
            "device": predictor.device,
            "runtime": {
                name: _version(name)
                for name in ("agentfem-learning", "neuraloperator", "torch", "numpy")
            },
        }
    )

    def predict(request):
        if any(np.iscomplexobj(x) for x in request.values()):
            raise ValueError("Real operator inputs are required.")
        batch = len(next(iter(request.values())))
        inputs = {}
        if parameters:
            inputs["parameters"] = {name: request[name] for name in parameters}
        if nodes is not None:
            for name in {nodes, queries}:
                if any(len(np.unique(x.T, axis=0)) != x.shape[1] for x in request[name]):
                    raise ValueError(
                        f"Duplicate coordinates in {name!r} require a separate trace contract."
                    )
            inputs["input_geometry"] = request[nodes].swapaxes(1, 2)
            inputs["output_queries"] = request[queries].swapaxes(1, 2)
        fields = {name: request[name] for name in predictor.input_names}
        shapes = {f.name: (batch, *f.shape) for f in trained.outputs}
        if batching == "single":
            # Decide domain eligibility before *any* forward pass. A failed
            # case cannot authorize partial results from this batch.
            response = learning.predict_fields(
                {"fields": fields, **inputs},
                domain=operator.domain,
                predict=lambda x: _single_cases(predictor, trained, x, batch),
                output_shapes=shapes,
            )
        else:
            response = operator.predict(fields, output_shapes=shapes, **inputs)
        if not response.in_domain or response.source != "neural_operator":
            raise ValueError("Expected direct, in-domain operator predictions.")
        return response.outputs

    return signature.bind(predict, signature=trained, revision=revision)
