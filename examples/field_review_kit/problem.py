# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Public input data only: 1 m rod, k = 10(1 + a x), k T' = 100, T(0) = 0."""

from importlib.machinery import PathFinder
from importlib.util import find_spec
from inspect import signature
from pathlib import Path

import numpy as np


def check_core():
    # Older releases eagerly initialise MPI on import of agentfem.learning.
    # Probe the paired build before importing that namespace on a laptop.
    package = find_spec("agentfem.learning") if find_spec("agentfem") else None
    if (
        package
        and package.submodule_search_locations
        and PathFinder.find_spec(
            "agentfem.learning.submission", package.submodule_search_locations
        )
    ):
        from agentfem import learning
    else:
        raise SystemExit("feature_missing: use the paired AgentFEM field-review build")
    if not (
        hasattr(learning, "FieldSignature")
        and hasattr(learning.FieldSignature, "bind_submission")
        and hasattr(learning, "evaluate_fields")
        and "partition_inputs" in signature(learning.evaluate_fields).parameters
    ):
        raise SystemExit("feature_missing: use the paired AgentFEM field-review build")
    return learning


learning = check_core()
X = np.linspace(0.0, 1.0, 65)
PROBLEM = learning.FieldSignature(
    layout="rod:1m:65-equispaced-increasing-x:v1",
    inputs=(learning.FieldEncoding("a", "input", "1", shape=()),),
    outputs=(
        learning.FieldEncoding(
            "rise", "output", "K", shape=X.shape, representation="point_samples"
        ),
    ),
)
GROUPS = {
    "training": ("1", "2"),  # reserved development cases; sample formula needs no fitting
    "validation": ("9", "29"),
    "calibration": ("6", "10", "14", "18", "22", "26", "30", "34", "38"),
    "test": ("7", "16", "25", "33"),
}
LIMITS = {"rise": {"worst_l2": 0.02, "peak_relative": 0.02}}


def inputs(ids):
    return {"a": np.asarray(ids, dtype=np.float64) / 100}


def challenge():
    # No labels. Each request is submitted once; order carries no meaning.
    ids = sorted({i for part, rows in GROUPS.items() if part != "training" for i in rows})
    return inputs(ids)


def new_directory(path):
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=False)
    return directory
