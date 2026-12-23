# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Recheck matched locations, not just matching array sizes or peak stresses."""

import argparse
from pathlib import Path

import numpy as np
from agentfem import learning, provenance, results

SIZES = (0.1743, 0.2587, 0.3129)
LEVELS = (0.035, 0.0175, 0.00875)
LOAD = 1.35e6
RADII_MM = (6, 12, 24, 48, 96)


def stations(family, size):
    """Ordered x,y [m] and disjoint named regions (the pipe mask is a subset)."""
    if family == "pipe":
        r, t = np.meshgrid(
            np.linspace(1 - size + 0.015, 0.985, 13),
            np.linspace(0.025, np.pi / 2 - 0.025, 37),
            indexing="ij",
        )
        points = np.column_stack(((r * np.cos(t)).ravel(), (r * np.sin(t)).ravel()))
        return points, {"bore_band": np.arange(len(points)) < 3 * 37}
    if family != "bracket":
        raise ValueError("Select the plane-stress bracket or pipe problem.")
    # Same registered probes as case.py, plus separate fixed-offset rings.
    base = [
        (x * size, y) for x in np.linspace(0.1, 0.9, 8) for y in np.linspace(0.025, 1.975, 12)
    ] + [
        (x, y * size)
        for x in np.linspace(size + 0.025, 1.975, 12)
        for y in np.linspace(0.1, 0.9, 8)
    ]
    theta = np.deg2rad(np.linspace(99, 351, 17))
    rays = np.column_stack([np.cos(theta), np.sin(theta)])
    points = np.vstack([base, *(size + r / 1000 * rays for r in RADII_MM)])
    offset = np.arange(len(points)) - len(base)
    regions = {"original": offset < 0}
    for i, r in enumerate(RADII_MM):
        regions[f"r{r}mm"] = (offset // len(theta)) == i
    return points, regions


def open_ends(points, size):
    """Independent polar field for the open-ended pipe; return Cartesian U and VM."""
    r2 = np.sum(points**2, axis=1)
    bore = 1 - size
    if not (0 < bore < 1 and np.all((r2 >= bore**2) & (r2 <= 1))):
        raise ValueError("Pipe probes must lie within the wall.")
    a = LOAD * bore**2 / (1 - bore**2)
    # sigma_r = A - B/r², sigma_theta = A + B/r², B = A*(1 m)²
    b_over_r2 = a / r2
    vm = np.sqrt(a**2 + 3 * b_over_r2**2)
    hoop_strain = ((1 - 0.3) * a + (1 + 0.3) * b_over_r2) / 210e9
    return points * hoop_strain[:, None], vm


def compare(reference, other, regions, *, pipe):
    x, u, vm = reference
    xhat, uhat, vmhat = other
    opts = {"reference_points": x, "predicted_points": xhat, "regions": regions}
    stress = learning.sampled_field_errors(vm[None, :], vmhat[None, :], **opts)
    displacement = learning.sampled_field_errors(u.T[None, :, :], uhat.T[None, :, :], **opts)
    report = {}
    for name, s in stress.items():
        d = displacement[name]
        passed = (
            s["worst_l2"] <= 0.01
            and s["worst_linf"] <= 0.02
            and d["worst_l2"] <= 0.005
            and (not pipe or d["worst_linf"] <= 0.02)
        )
        report[name] = {"within_limits": passed, "stress": s, "displacement": d}
    return report


def check_negative(exact, regions):
    x, u, vm = exact
    shifted = tuple(np.roll(a, 1, axis=0) for a in exact)
    try:
        compare(exact, shifted, regions, pipe=True)
    except ValueError as exc:
        if "probe coordinates" not in str(exc):
            raise
    else:
        raise ValueError("Cyclic probe permutation went undetected.")
    rotated = np.column_stack((-u[:, 1], u[:, 0]))
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(u, axis=1))
    control = compare(exact, (x, rotated, vm), regions, pipe=True)["all"]
    if control["within_limits"]:
        raise ValueError("Vector rotation was not rejected.")
    return control["displacement"]["worst_l2"]


def score(family, size, levels):
    x, regions = stations(family, size)
    if len(levels) != len(LEVELS) or any(not np.array_equal(x, row[0]) for row in levels):
        raise ValueError("Missing, reordered or changed probe coordinates.")
    pipe = family == "pipe"
    if pipe:
        exact = x, *open_ends(x, size)
        reference = "open_ends"
        metrics = [compare(exact, row, regions, pipe=True) for row in levels]
    else:
        reference = "finest_mesh"
        metrics = [compare(levels[-1], row, regions, pipe=False) for row in levels[:-1]]
    # For the bracket the two finest levels must agree. There is no analytical
    # solution here, and the points avoid the mathematical corner itself.
    outcome = {
        "reference": reference,
        "candidate_meshes_m": list(LEVELS[: len(metrics)]),
        "scores": metrics,
        "unresolved": [name for name, row in metrics[-1].items() if not row["within_limits"]],
    }
    if pipe:
        outcome["rotation_control_l2"] = check_negative(exact, regions)
    return outcome


def run(root):
    from case import solve
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Use one serial process.")
    root.mkdir(exist_ok=False, parents=True)
    result = results.SimulationResult("registered-structure-probes")
    result.metadata.update(
        scope="P2 u (m), continuous projected P1 von Mises (Pa); not a boundary maximum",
        sizes_m=SIZES,
        nominal_h_m=LEVELS,
        load_Pa=LOAD,
        evidence={},
    )
    for name, source in (
        ("problem", Path(__file__).with_name("case.py")),
        ("protocol", Path(__file__)),
    ):
        result.add_artifact(name, root / f"{name}.py.txt").write_bytes(source.read_bytes())
    unresolved = 0
    for family in ("pipe", "bracket"):
        for size in SIZES:
            x, _ = stations(family, size)
            name = f"{family}_{round(size * 10000)}"
            levels = [solve(family, size, LOAD, h=h, queries=x.copy()) for h in LEVELS]
            path = root / f"{name}.npz"
            np.savez_compressed(
                path,
                x=np.stack([row[0] for row in levels]),
                u=np.stack([row[1] for row in levels]),
                vm=np.stack([row[2] for row in levels]),
            )
            result.add_artifact(name, path)
            details = score(family, size, levels)
            result.metadata["evidence"][name] = details
            unresolved += bool(details["unresolved"])
            print(name, "unresolved:", details["unresolved"], flush=True)
    result.add_quantity("cases_with_unresolved_regions", unresolved, unit="1")
    path = result.write_manifest(root / "result.json")
    receipt = provenance.verify_manifest(path)
    if not receipt.verified:
        raise RuntimeError(receipt.issues)
    print(receipt.seal_id)
    return unresolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    raise SystemExit(int(run(parser.parse_args().output.resolve()) > 0))
