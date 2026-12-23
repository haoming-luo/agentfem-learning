"""One pinned four-tip plate: physical, extraction and visualization checks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from agentfem import fracture, provenance, results
from equilibrium_audit import audit as bulk_check
from interaction_audit import interaction
from ring_audit import audit as shifted_check

from agentfem_learning.neural_fields import xdem


def geometry(problem, record):
    """Do not let an archived candidate set its own expected factors."""
    a, b = (c.length / 2 for c in problem.cracks.cracks)
    if (a, b) not in {(1.0, 1.0), (1.0, 0.75), (0.75, 1.0)}:
        raise ValueError("Unexpected crack length.")
    material = fracture.linear_elastic_fracture_material(
        young_modulus=1e5, poisson_ratio=0.3, assumption="plane_strain"
    )
    expected = xdem.two_collinear_cracks_domain_problem(
        material, half_crack_length=a, right_half_crack_length=b, remote_stress=1000.0
    )
    for key in ("domain", "cracks", "material", "conditions", "active_tip_ids"):
        if problem.summary()[key] != expected.summary()[key]:
            raise ValueError(f"Unexpected plate {key}.")
    if (
        json.loads(json.dumps(expected.metadata["reference"]))
        != json.loads(json.dumps(problem.metadata["reference"]))
        or problem.metadata["reference_scale"] != expected.metadata["reference_scale"]
    ):
        raise ValueError("Changed reference or normalization.")
    settings = record["metadata"]["training"]
    plan = record["metadata"]["specification"]["integration"]["training"]
    if not (
        settings["seed"] == 2026
        and settings["adam_epochs"] == 1000
        and settings["lbfgs_steps"] == 12
        and settings["hidden_layers"] == [48] * 3
        and settings["crack_face_penalty"] == 0.01
        and settings["dtype"] == "float64"
        and settings["resolved_device"] == "cpu"
        and problem.metadata["mirror_y"] is True
        and problem.metadata["sheet_order"] == 2
        and problem.metadata["neural_representation"] == "elastic_sheet_potentials"
        and plan["count"] == 16384
        and plan["seed"] == 2026
    ):
        raise ValueError("Unexpected training or integration protocol.")
    return [a, b]


def interleaved_tips(path, problem, meta, shifted):
    """Join by tip identity and confirm exported physical units, not CSV row order."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = set(problem.active_tip_ids)
    if len(rows) != 4 or {r["tip_id"] for r in rows} != ids:
        raise ValueError("Tip identities lost or duplicated.")
    source = meta["stress_intensity"]
    if source["crack_fingerprint"] != problem.cracks.fingerprint:
        raise ValueError("Geometry mismatch.")
    original = {r["tip_id"]: r for r in source["reports"]}
    other = {r["tip_id"]: r for r in shifted["reports"]["reports"]}
    if original.keys() != ids or other.keys() != ids:
        raise ValueError("Incomplete ring reports.")
    for item in rows:
        tip = item["tip_id"]
        full = original[tip]
        if not (
            item["crack_id"] == full["crack_id"] == problem.cracks.tip(tip).crack_id
            and item["crack_fingerprint"] == problem.cracks.fingerprint
            and item["tip_status"] == full["status"]
            and item["stress_intensity_unit"] == full["stress_intensity_unit"] == "Pa*sqrt(m)"
            and item["j_unit"] == full["j_unit"] == "J/m^2"
            and all(float(item[k]) == full[k] for k in ("K_I", "K_II", "J", "path_variation"))
            and full["integration_radii"] != other[tip]["integration_radii"]
        ):
            raise ValueError(f"Tip identity, output or ring check failed at {tip}.")
    return rows


def inspect_surface(problem, field, archive, view):
    """Read through VTK and exercise warp, including every line and cut face."""
    import pyvista as pv

    grid = pv.read(view)
    if grid.active_vectors_name != "Displacement":
        raise ValueError("Warp requires a default displacement vector.")
    np.testing.assert_allclose(grid.area, problem.domain.area, rtol=1e-12, atol=0.0)
    warp = grid.warp_by_vector("Displacement", factor=1.0)
    np.testing.assert_allclose(
        warp.points, grid.points + grid["Displacement"], atol=1.0e-12, rtol=0.0
    )
    on_line = grid["TraceSample"] == 1
    side = grid["CrackSide"]
    ids = grid["CrackId"]
    with np.load(archive, allow_pickle=False) as data:
        trace = data["crack_trace_coordinates"]
        np.testing.assert_array_equal(grid["SampleXY"][on_line], trace)
        np.testing.assert_array_equal(
            grid.points[on_line, :2], data["crack_trace_visual_coordinates"]
        )
        np.testing.assert_array_equal(side[on_line], data["crack_trace_side"])
        np.testing.assert_array_equal(
            grid["Displacement"][on_line, :2], data["crack_trace_displacement"]
        )
        stress = grid["Stress"].reshape(-1, 3, 3)
        np.testing.assert_array_equal(stress[on_line, :2, :2], data["crack_trace_stress"])
        for index, crack in enumerate(problem.cracks.cracks, 1):
            np.testing.assert_array_equal(
                ids[on_line] == index, data["crack_trace_id"] == crack.crack_id
            )

    selected = side != 0
    xy = grid["SampleXY"][selected]
    np.testing.assert_allclose(
        field.displacement(xy), grid["Displacement"][selected, :2], atol=1.0e-12, rtol=1e-10
    )
    np.testing.assert_allclose(
        field.stress(xy), stress[selected, :2, :2], atol=1.0e-7, rtol=1e-9
    )
    np.testing.assert_allclose(
        stress[:, 2, 2],
        problem.material.poisson_ratio * (stress[:, 0, 0] + stress[:, 1, 1]),
        atol=1.0e-10,
        rtol=1e-12,
    )
    opening = {}
    for index, crack in enumerate(problem.cracks.cracks, 1):
        for role, mask in (("trace", on_line), ("surface", ~on_line)):

            def paired(which, mask=mask, index=index):
                idx = np.flatnonzero(mask & (side == which) & (ids == index))
                return idx[np.argsort(grid.points[idx, 0])]

            pos, neg = paired(1), paired(-1)
            if not len(pos) or (role == "trace" and len(pos) != 64):
                raise ValueError("Missing face stations.")
            np.testing.assert_allclose(grid.points[pos], grid.points[neg], rtol=0, atol=1e-12)
            cod = (grid["Displacement"][pos, :2] - grid["Displacement"][neg, :2]) @ crack.normal
            if not np.all(cod > 0):
                raise ValueError("Collapsed or reversed opening.")
            opening[crack.crack_id + "_" + role] = {
                "stations": len(pos),
                "min_m": float(cod.min()),
                "max_m": float(cod.max()),
            }
    # The two tested slits are horizontal: a polygon may touch but must not
    # straddle an open segment. Labels on the lines alone cannot establish this.
    for kind, vertices in grid.cells_dict.items():
        if kind == 3:
            if (
                not np.all(on_line[vertices])
                or np.any(np.ptp(side[vertices], axis=1))
                or np.any(np.ptp(ids[vertices], axis=1))
            ):
                raise ValueError("Trace lines bridge distinct faces.")
            continue
        if kind not in (5, 9) or on_line[vertices].any():
            raise ValueError("Unexpected surface cell.")
        coords = grid.points[vertices]
        ys = coords[:, :, 1]
        for crack in problem.cracks.cracks:
            crossed = (
                (ys.min(axis=1) < -1e-12)
                & (ys.max(axis=1) > 1e-12)
                & (coords[:, :, 0].min(axis=1) < crack.end[0] - 1e-12)
                & (coords[:, :, 0].max(axis=1) > crack.start[0] + 1e-12)
            )
            if np.any(crossed):
                raise ValueError("Bulk interpolates across an open crack.")
    return {
        "area": float(grid.area),
        "opening": opening,
        "points": grid.n_points,
        "warp_error": float(np.max(np.abs(warp.points - grid.points - grid["Displacement"]))),
    }


def run(path, seal, output):
    problem, field = xdem.load_finite_domain_field(path, expected_seal=seal)
    record = json.loads(path.read_bytes())
    meta = record["metadata"]
    sizes = geometry(problem, record)
    shifted = shifted_check(path)
    bulk = bulk_check(path)
    if not shifted["source_seal"] == bulk["source_seal"] == seal:
        raise ValueError("Changed source during replay.")
    physical = interleaved_tips(
        path.parent / record["artifacts"]["stress_intensity_csv"], problem, meta, shifted
    )
    controls = xdem.review_finite_domain(path, expected_seal=seal)
    gaps = {
        "original": interaction(meta["published_benchmark"]["tips"]),
        "shifted": interaction(shifted["shifted"]["tips"]),
    }
    edges = [xdem.traction_balance(problem, field, order=n) for n in (32, 64)]
    worst = max(
        values[key]
        for values in edges
        for key in (
            "relative_net_force",
            "relative_net_moment",
            "relative_prescribed_force",
            "relative_prescribed_moment",
            "worst_relative_rms",
        )
    )
    output.mkdir(exist_ok=False, parents=True)
    view = xdem.export_finite_domain_view(path, output / "split.vtu", expected_seal=seal)
    surface = inspect_surface(
        problem, field, path.parent / record["artifacts"]["neural_field"], view
    )
    accepted = (
        all(check["accepted"] for check in controls.values())
        and shifted["consistent"]
        and bulk["passed"]
        and worst <= 0.05
    )
    verified = provenance.verify_manifest(path)
    if not verified.verified or verified.seal_id != seal:
        raise ValueError("Changed input.")
    result = results.SimulationResult("four_tip_replay")
    result.add_artifact("split_surface", view.resolve())
    result.metadata["comparison"] = {
        "source_seal": seal,
        "half_lengths": sizes,
        "field_checks": controls,
        "original": meta["published_benchmark"],
        "physical": physical,
        "shifted": shifted,
        "bulk": bulk,
        "boundary": edges,
        "visualization": surface,
        "contrasts": gaps,
        "diagnostics_passed": bool(accepted),
    }
    manifest = result.write_manifest((output / "review.json").resolve())
    receipt = provenance.verify_manifest(manifest)
    if not receipt.verified:
        raise ValueError("Missing derived view.")
    print(
        json.dumps(
            {
                "review": receipt.seal_id,
                "passed": bool(accepted),
                "worst_boundary": worst,
                "contrasts": gaps["original"],
            },
            allow_nan=False,
        )
    )
    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.manifest, args.seal, args.output) else 1)
