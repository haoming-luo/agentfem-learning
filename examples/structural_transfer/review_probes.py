# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Recompute all numerical comparisons using only the core, NumPy and sealed arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import provenance
from registered_probes import LEVELS, LOAD, SIZES, score, stations


def _matches(observed, reported):
    """Allow roundoff across BLAS implementations, never change a decision."""
    if type(observed) is not type(reported):
        return False
    if isinstance(observed, dict):
        return observed.keys() == reported.keys() and all(
            _matches(v, reported[k]) for k, v in observed.items()
        )
    if isinstance(observed, list):
        return len(observed) == len(reported) and all(
            _matches(a, b) for a, b in zip(observed, reported, strict=True)
        )
    if isinstance(observed, float):
        return bool(np.isclose(observed, reported, atol=0, rtol=1e-11))
    return observed == reported


def read(path, *, seal):
    record = provenance.read_verified_manifest(path, expected_seal=seal)
    info = record["metadata"]
    if (
        record["name"] != "registered-structure-probes"
        or record["status"] != "completed"
        or tuple(info["sizes_m"]) != SIZES
        or tuple(info["nominal_h_m"]) != LEVELS
        or info["load_Pa"] != LOAD
    ):
        raise ValueError("Unexpected configuration.")
    observations = {}
    for family in ("pipe", "bracket"):
        for size in SIZES:
            name = f"{family}_{round(size * 10000)}"
            filename = f"{name}.npz"
            if record["artifacts"].get(name) != filename:
                raise ValueError("Unexpected field file.")
            with np.load(path.with_name(filename), allow_pickle=False) as saved:
                x, u, vm = (saved[k] for k in ("x", "u", "vm"))
            expected = (len(LEVELS), *stations(family, size)[0].shape)
            if x.shape != expected or u.shape != expected or vm.shape != expected[:2]:
                raise ValueError("Unexpected structure field layout.")
            observations[name] = score(family, size, list(zip(x, u, vm, strict=True)))
    if not _matches(observations, info["evidence"]):
        raise ValueError("Numerical report disagrees with sampled fields.")
    pending = {k: v["unresolved"] for k, v in observations.items() if v["unresolved"]}
    totals = [
        q["value"]
        for q in record["quantity_records"]
        if q["name"] == "cases_with_unresolved_regions" and q["unit"] == "1"
    ]
    if totals != [len(pending)]:
        raise ValueError("Wrong count of cases with unresolved regions.")
    return pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seal", required=True)
    args = parser.parse_args()
    print(json.dumps(read(args.manifest, seal=args.seal)))
