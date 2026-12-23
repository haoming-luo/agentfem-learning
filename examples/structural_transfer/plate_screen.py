"""Route fresh geometries to a frozen field model or FEM, then audit every decision."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import campaigns, learning
from case import solve
from plate_band_audit import score
from plate_bands import BANDS, digest, geometry_ids, plate_regions, save
from plate_tolerance import prepare


def calibration(folder, protocol, model, band):
    """Rebuild bounds from the original 59 signed-off calibration records only."""
    planned = protocol["draws"]["calibration"][band]
    fields = {}
    for row in campaigns.read_records(folder / ("fit_" + band)):
        parameters = row.case.parameters
        i = row.case.index
        if (
            i >= len(planned)
            or planned[i] != [parameters["radius"], parameters["spacing"]]
            or i in fields
        ):
            raise ValueError("Incorrect calibration record")
        fields[i] = row.outcome.provenance
    if set(fields) != set(range(len(planned))):
        raise ValueError("Incomplete calibration split")
    values = {
        k: np.stack([fields[i][k] for i in range(len(fields))]) for k in ("points", "vm", "u")
    }
    return learning.calibrate_field_errors(
        model,
        calibration=(
            geometry_ids(planned),
            (np.asarray(planned), values.pop("points")),
            values,
        ),
        model_id=protocol["model"],
        development_ids=protocol["development"],
        limits=protocol["limits"],
        regions=plate_regions,
        region_limits=protocol["region_limits"],
        coverage=protocol["coverage"],
        confidence=protocol["confidence"],
    )


def probe_positions(radius, spacing):
    x = 1.5 + np.array([-0.5, 0.5]) * spacing
    rings = np.linspace(radius + 0.018, 0.46, 4)
    theta = np.arange(24) * np.pi / 12
    offsets = rings[:, None, None] * np.stack([np.cos(theta), np.sin(theta)], -1)
    centers = np.column_stack((x, np.full(2, 0.5)))
    return (centers[:, None, None] + offsets).reshape(1, -1, 2)


def freeze(root, folder):
    protocol, model = prepare(root)
    bounds = json.loads((folder / "thresholds.json").read_bytes())
    prior = json.loads((folder / "report.json").read_bytes())
    if (
        protocol != json.loads((folder / "plan.json").read_bytes())
        or bounds["plan_sha256"] != digest(folder / "plan.json")
        or prior["thresholds_sha256"] != digest(folder / "thresholds.json")
        or not prior["passed"]
    ):
        raise ValueError("Unverified calibration source")
    used = set(protocol["development"])
    for split in protocol["draws"].values():
        for rows in split.values():
            used.update(geometry_ids(rows))
    limits = protocol["region_limits"]
    peak_limit = max(region["vm"]["worst_linf"] for region in limits.values())
    if set(limits) != {"left_inner", "right_inner", "outer"}:
        raise ValueError("Require a bound covering every probe")
    policies = {}
    for (band, (lo, hi)), seed in zip(
        BANDS.items(), np.random.SeedSequence(6121806).spawn(3), strict=True
    ):
        receipt = calibration(folder, protocol, model, band)
        previous = bounds["by_band"][band]
        if (
            not receipt["within_limits"]
            or not prior["bands"][band]["passed"]
            or receipt["rank"] != 58
            or receipt["model_id"] != previous["model_id"]
        ):
            raise ValueError("Rejected radius band")
        np.testing.assert_allclose(receipt["bound"], previous["bound"], rtol=1e-12, atol=0)
        rng = np.random.Generator(np.random.PCG64(seed))
        points = rng.uniform([lo, 1.0], [hi, 1.6], size=(30, 2)).tolist()
        ids = geometry_ids(points)
        if len(set(ids)) != len(points) or used.intersection(ids):
            raise ValueError("Geometry collision")
        used.update(ids)
        policies[band] = {
            "calibration_id": receipt["calibration_id"],
            "draws": points,
            "relative_peak_bound": peak_limit * receipt["bound"],
        }
    return (
        protocol,
        model,
        {
            "source": digest(Path(__file__)),
            "case": digest(Path(__file__).with_name("case.py")),
            "report": digest(folder / "report.json"),
            "model": protocol["model"],
            "screen_Pa": 3.6e6,
            "criteria": "No wrong classification, all routed surrogate scores <= 1, at least 50% direct.",
            "bands": policies,
        },
    )


def route(point, policy, limit, model, protocol):
    radius, spacing = point
    request = np.array([point]), probe_positions(radius, spacing)
    masks = plate_regions(request)
    if not np.all(np.sum(list(masks.values()), axis=0) == 1):
        raise ValueError("Missing or duplicate probes")
    observed = {}
    solves = []

    def fem(_):
        probes, u, vm = solve(
            "plate", radius, protocol["load_Pa"], h=protocol["h"], spacing=spacing
        )
        np.testing.assert_allclose(probes, request[1][0], atol=1e-14, rtol=0)
        solves.append({"vm": vm[None, None], "u": u.T[None]})
        return solves[-1]

    def physical(_, fields):
        return bool(np.min(fields["vm"]) >= 0 and np.mean(fields["u"][0, 0]) > 0)

    def decisive(q, fields):
        # |p-y| <= e*y for the two nonnegative probe maxima, so invert using
        # the reference denominator, not a symmetric interval about p.
        e = policy["relative_peak_bound"]
        if not 0 <= e < 1:
            raise ValueError("Invalid relative bound")
        peak = float(fields["vm"].max())
        low, high = peak / (1 + e), peak / (1 - e)
        observed.update(predicted_Pa=peak, interval_Pa=[low, high])
        return physical(q, fields) and (high < limit or low >= limit)

    result = learning.predict_fields(
        request,
        source="symmetric_multifidelity_interpolation",
        predict=model,
        domain=lambda _: 0.15 <= radius <= 0.35 and 1 <= spacing <= 1.6,
        output_shapes={"vm": (1, 1, 192), "u": (1, 2, 192)},
        check=decisive,
        fallback=fem,
        fallback_check=physical,
    )
    direct = result.source != "high_fidelity_fallback"
    if len(solves) != int(not direct):
        raise ValueError("Unexpected FEM count")
    # The independent audit happens only after the route and decision are fixed.
    predicted = float(result.outputs["vm"].max())
    flag = predicted >= limit
    truth = fem(request) if direct else solves[0]
    target = float(truth["vm"].max())
    normalized, driver = score(request, truth, result.outputs, protocol)
    return {
        **observed,
        "geometry": point,
        "source": result.source,
        "direct": direct,
        "flag": flag,
        "reference_Pa": target,
        "correct": flag == (target >= limit),
        "direct_error_ratio": normalized if direct else None,
        "driver": driver if direct else None,
    }


def run(root, folder, output):
    protocol, model, plan = freeze(root, folder)
    output.mkdir()
    save(output / "plan.json", plan)
    rows = []
    for band, policy in plan["bands"].items():
        for point in policy["draws"]:
            record = route(point, policy, plan["screen_Pa"], model, protocol)
            save(output / (geometry_ids([point])[0] + ".json"), record)
            rows.append(record)
        print(band, len(rows), flush=True)
    direct = [row for row in rows if row["direct"]]
    worst = max((row["direct_error_ratio"] for row in direct), default=None)
    report = {
        "plan_sha256": digest(output / "plan.json"),
        "direct": len(direct),
        "fallback": len(rows) - len(direct),
        "total_FEM_including_audit": len(rows),
        "wrong_direct": sum(not row["correct"] for row in direct),
        "wrong_unchecked": sum(
            (row["predicted_Pa"] >= plan["screen_Pa"])
            != (row["reference_Pa"] >= plan["screen_Pa"])
            for row in rows
        ),
        "worst_direct_error_ratio": worst,
        "accepted": len(direct) >= len(rows) / 2
        and all(row["correct"] for row in rows)
        and worst <= 1,
    }
    save(output / "report.json", report)
    print(report)
    return report["accepted"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tolerance_study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.root, args.tolerance_study, args.output) else 1)
