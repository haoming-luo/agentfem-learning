# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Put a reviewed chart deployment behind the unchanged physical problem."""

import numpy as np
from agentfem import learning, provenance
from plate_chart import coordinates, specification
from plate_screen import probe_positions
from plate_workbench import positions, problem

from agentfem_learning.neural_operators import load_operator


def inside(packed):
    chart = packed["input_geometry"]
    parameters = packed["parameters"]
    p = np.column_stack((parameters["radius"], parameters["spacing"]))
    values = packed["fields"]["probe_shift"]
    if not np.array_equal(chart, packed["output_queries"]) or not np.array_equal(
        chart, np.broadcast_to(probe_positions(0.25, 1.30), chart.shape)
    ):
        return False
    if not np.all((p >= [0.15, 1.0]) & (p <= [0.35, 1.60])):
        return False
    expected = np.concatenate([probe_positions(r, d) for r, d in p])
    return bool(np.array_equal(values, (expected - chart).transpose(0, 2, 1)))


def signature():
    spec = specification()
    return learning.FieldSignature(
        inputs=(
            *spec.inputs,
            *(
                learning.FieldEncoding(name, "condition", "m", shape=())
                for name in ("radius", "spacing")
            ),
            learning.FieldEncoding(
                "chart",
                "coordinate",
                "m",
                ("x", "y"),
                shape=(2, 192),
                representation="point_samples",
                mesh_policy="registered_mesh_family",
                metadata={"coordinate_system": "cartesian"},
            ),
        ),
        outputs=spec.outputs,
        layout="plate-chart:.25m:1.30m:192:v1",
    )


def bind(path, *, seal, partitions):
    predictor = load_operator(
        path, expected_seal=seal, expected_partitions=partitions, domain=inside, device="cpu"
    )
    inner = predictor.bind(
        signature(),
        boundary_encoding=specification().boundary_encoding,
        domain_revision="registered-plate-map:v1",
    )
    spec = problem()

    def physical(q):
        return inner(coordinates(*positions(q)))

    return spec.bind(
        physical,
        signature=spec,
        revision=provenance.content_fingerprint(
            {"binding": "geometry-pullback-v1", "operator": inner.model_id}
        ),
    )
