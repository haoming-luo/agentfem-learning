# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Public probes and input groups; no reviewer labels or solver imports."""

from importlib.machinery import PathFinder
from importlib.util import find_spec

import numpy as np


def paired_core():
    # Legacy releases may initialize MPI on import; avoid it on a review laptop.
    package = find_spec("agentfem.learning")
    if (
        package
        and package.submodule_search_locations
        and PathFinder.find_spec(
            "agentfem.learning.submission", package.submodule_search_locations
        )
    ):
        from agentfem import learning, provenance

        if hasattr(learning.FieldSignature, "submit_samples"):
            return learning, provenance
    raise SystemExit("feature_missing: use a paired core with FieldSignature.submit_samples")


def probes():
    x = (np.arange(17) + np.sqrt(2) / 3) / 17
    y = (np.arange(19) + np.sqrt(3) / 4) / 19
    return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)


learning, provenance = paired_core()
POINTS = probes()
POINTS.flags.writeable = False
GROUPS = {
    "training": ("2", "4"),  # reserved; neither numerical solver fits any data
    "validation": ("12", "28"),
    "calibration": ("5", "9", "13", "17", "21", "25", "29", "33", "37"),
    "test": ("8", "16", "24", "32"),
}
PUBLIC = tuple(i for key, ids in GROUPS.items() if key != "training" for i in ids)
SPEC = learning.FieldSignature(
    layout="heat:unit-square:two-source-modes:zero-boundary:v1",
    inputs=(learning.FieldEncoding("b", "condition", "1", shape=()),),
    outputs=(
        learning.FieldEncoding(
            "rise",
            "output",
            "K",
            shape=(len(POINTS),),
            representation="point_samples",
            mesh_policy="mesh_independent_coordinates",
            metadata={
                "xy_m": provenance.content_fingerprint(POINTS.tolist()),
                "order": "x_fast",
            },
        ),
    ),
    output_bounds={"rise": (0, 14)},
)


def inputs(ids):
    return {"b": np.asarray(ids, dtype=np.float64) / 100}
