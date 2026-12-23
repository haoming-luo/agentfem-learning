# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Two-stage IID plate screen. Generating a plan never permits a reference solve."""

import argparse
import json
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
from agentfem import learning, provenance
from plate_bands import digest, geometry_ids, reference, save
from plate_compare import plate_regions
from plate_online import THRESHOLD, load_selected, positions, query
from plate_risk_audit import BLOCK, SEED, SIZE

EXAMPLES = Path(__file__).resolve().parent
SOURCES = ("case.py", *(p.name for p in sorted(EXAMPLES.glob("plate_*.py"))))
DEPS = (
    "agentfem",
    "agentfem-learning",
    "numpy",
    "scipy",
    "fenics-dolfinx",
    "petsc4py",
    "mpi4py",
    "gmsh",
)


def plan(base, out, protocol_file, prior_file):
    """A project owner must list all previous geometries before staging."""
    previous = np.asarray(json.loads(prior_file.read_bytes()))
    if (
        previous.ndim != 2
        or not previous.size
        or previous.shape[1] != 2
        or previous.dtype.kind not in "iuf"
        or not np.isfinite(previous).all()
    ):
        raise ValueError("Expected a nonempty table of previous radius, spacing pairs.")
    prior = set(geometry_ids(previous))
    source = base / "calibration.json"
    frozen = json.loads(source.read_bytes())
    prior.update(key for part in frozen["partitions"].values() for key in part)
    m, c = load_selected(base)
    calibration = c["calibration_id"]
    if not protocol_file.read_bytes().strip():
        raise ValueError("Provide the trial protocol before staging.")
    protocol = digest(protocol_file)
    source_id = digest(source)
    rng = np.random.Generator(np.random.PCG64(SEED))
    rows = rng.uniform([0.15, 1.0], [0.35, 1.6], size=(SIZE, 2)).tolist()
    ids = set(geometry_ids(rows))
    if len(ids) != SIZE or ids.intersection(prior):
        raise ValueError("Not new")
    policy = provenance.content_fingerprint(
        {"protocol": protocol, "source": source_id, "calibration": calibration}
    )
    predictions = []
    for row in rows:
        q = query(*row)
        record = {}

        def domain(r):
            return bool(0.15 <= r["radius"][0] <= 0.35 and 1 <= r["spacing"][0] <= 1.6)

        def screen(x, y, record=record):
            interval = learning.calibrated_peak_interval(
                y["vm"],
                field="vm",
                model_id=m.model_id,
                calibration=c,
                expected_calibration=calibration,
                regions=plate_regions(positions(x)),
            )
            record.update(
                vm=y["vm"][0].tolist(),
                u=y["u"][0].tolist(),
                interval=interval[0].tolist(),
            )
            return bool(
                y["vm"].min() >= 0
                and y["u"][0, 0].mean() > 0
                and learning.threshold_clear(interval, threshold=THRESHOLD)
            )

        d = learning.route_fields(q, model=m, policy_id=policy, domain=domain, check=screen)
        record["decision"] = d.summary()
        if (
            d.status not in {"direct", "deferred"}
            or d.summary()["reference_calls"]
            or "vm" not in record
        ):
            raise RuntimeError("Abort before references")
        if d.status == "direct":
            for key in ("vm", "u"):
                np.testing.assert_array_equal(d.prediction.outputs[key][0], record[key])
        predictions.append(record)
    requests = [m.signature.request_id(query(*r)) for r in rows]
    a = learning.audit_field_decisions(
        [r["decision"] for r in predictions], expected_requests=requests
    )
    evidence = {
        "protocol": protocol,
        "driver": digest(Path(__file__)),
        "files": {name: digest(EXAMPLES / name) for name in SOURCES},
        "versions": {pkg: metadata.version(pkg) for pkg in DEPS},
        "source": source_id,
        "calibration": calibration,
        "model": m.model_id,
        "excluded": len(prior),
        "inventory": provenance.content_fingerprint(sorted(prior)),
        "geometries": rows,
        "predictions": predictions,
        "policy": policy,
        "requests": requests,
        "audit": a,
    }
    out.mkdir()
    save(out / "plan.json", evidence)
    print(digest(out / "plan.json"), len(prior), a["counts"])


def execute(out, pin, allowance):
    """Never start a partial block or top up an exhausted budget."""
    if allowance != 2 * SIZE:
        raise ValueError(f"Set an explicit ceiling of {2 * SIZE} individual reference calls.")
    path = out / "plan.json"
    if digest(path) != pin:
        raise ValueError("Unexpected plan")
    p = json.loads(path.read_bytes())
    if (
        p["driver"] != digest(Path(__file__))
        or p["files"] != {k: digest(EXAMPLES / k) for k in SOURCES}
        or p["versions"] != {pkg: metadata.version(pkg) for pkg in DEPS}
    ):
        raise ValueError("Different implementation or dependency")
    rows = p["geometries"]
    expected = np.random.Generator(np.random.PCG64(SEED)).uniform(
        [0.15, 1.0], [0.35, 1.6], size=(SIZE, 2)
    )
    if rows != expected.tolist() or SIZE % BLOCK:
        raise ValueError("Not the planned sample")
    if (out / "complete.json").exists():
        raise ValueError("Trial already completed.")
    blocks = out / "blocks"
    blocks.mkdir()
    start = perf_counter()
    for index in range(SIZE // BLOCK):
        folder = blocks / f"{index:02d}"
        folder.mkdir()

        def run(name, items, h, folder=folder):
            tick = perf_counter()
            ids, (params, points), fields = reference(
                folder / name, items, {"h": h, "load_Pa": 1e6, "plan": pin}
            )
            if ids != geometry_ids(items):
                raise ValueError("Reordered")
            for j, pair in enumerate(params):
                np.testing.assert_allclose(
                    query(*pair)["probes"][0].T, points[j], atol=1e-12, rtol=0
                )
            if (
                not all(np.isfinite(fields[k]).all() for k in ("u", "vm"))
                or np.min(fields["vm"]) < 0
                or np.min(fields["u"][:, 0].mean(axis=-1)) <= 0
            ):
                raise ValueError("Unphysical fields")
            return fields["vm"].max(axis=(1, 2)), perf_counter() - tick

        items = rows[BLOCK * index : BLOCK * (index + 1)]
        peaks, cost = run("medium", items, 0.0175)
        which = np.flatnonzero(abs(peaks - THRESHOLD) <= 180000).tolist()
        high, t = run("fine", [items[i] for i in which], 0.011) if which else ([], 0.0)
        save(
            folder / "observed.json",
            {
                "plan": pin,
                "block": index,
                "medium": peaks.tolist(),
                "additional": which,
                "fine": list(high),
                "medium_seconds": cost,
                "fine_seconds": t,
            },
        )
        files = {
            f.relative_to(folder).as_posix(): digest(f)
            for f in folder.rglob("*")
            if f.is_file()
        }
        save(folder / "seal.json", files)
        print(
            index,
            len(which),
            digest(folder / "seal.json"),
            round(perf_counter() - start, 2),
            flush=True,
        )
    save(
        out / "complete.json",
        {
            "plan": pin,
            "wall_s": perf_counter() - start,
            "receipts": [digest(blocks / f"{i:02d}/seal.json") for i in range(SIZE // BLOCK)],
        },
    )
    print("done", digest(out / "complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("plan")
    for key in ("base", "folder", "protocol", "previous"):
        prepare.add_argument(key, type=Path)
    solve = commands.add_parser("execute")
    solve.add_argument("folder", type=Path)
    solve.add_argument("pin")
    solve.add_argument("--allow-up-to", type=int, required=True)
    args = parser.parse_args()
    if args.action == "plan":
        plan(args.base, args.folder, args.protocol, args.previous)
    else:
        execute(args.folder, args.pin, args.allow_up_to)
