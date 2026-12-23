"""Preregister a comparison, then generate independent FEM labels and test only winners."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from case import solve
from rank import score

FAMILIES = ("plate", "bracket", "pipe")


def design():
    # Stratify sizes, independent of predictions. Use the same schedule for each family.
    rng = np.random.Generator(np.random.PCG64(6121802))
    return (0.15 + (np.arange(12) + rng.uniform(0.05, 0.95, 12)) * (0.20 / 12)).tolist()


def sources():
    return {
        file: hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()
        for file in ("case.py", "rank.py", "operator_case.py", "frozen_ranking.py")
    }


def run(args):
    root = args.root.resolve()
    folder = root / args.name
    folder.mkdir(exist_ok=True)
    policy_path = folder / "selection.json"
    test = folder / "references"
    sizes = design()
    options = {"sizes": sizes, "operators": args.operators, "folder": test}
    plan = {
        "sources": sources(),
        "sizes_m": sizes,
        "traction_pa": 1.5e6,
        "reference_h_m": 0.0175,
        "seed": args.seed,
        "models": {},
    }
    if args.phase == "freeze":
        if policy_path.exists() or test.exists():
            raise FileExistsError("A fresh experiment directory is required.")
        for family in FAMILIES:
            if not (args.operators / family / "result.json").is_file():
                raise FileNotFoundError(f"Missing operator result for {family}.")
            report = score(root, family, args.seed, **options, validation_only=True)
            plan["models"][family] = report
            print(family, report["selected"], report["selection_id"], flush=True)
        with policy_path.open("x") as stream:
            json.dump(plan, stream, indent=2, allow_nan=False)
        return all(row["selected"] is not None for row in plan["models"].values())

    raw = policy_path.read_bytes()
    saved = json.loads(raw)
    if any(saved[k] != v for k, v in plan.items() if k != "models"):
        raise ValueError("Experiment sources or protocol changed after freezing.")
    if any(not saved["models"][family]["selected"] for family in FAMILIES):
        raise ValueError("No eligible model for at least one family.")
    if args.phase == "solve":
        test.mkdir(exist_ok=True)
        for family in FAMILIES:
            target = test / f"{family}.npz"
            if target.exists():
                raise FileExistsError(target)
            results = []
            for size in sizes:
                start = perf_counter()
                pts, _, vm = solve(family, size, plan["traction_pa"], h=plan["reference_h_m"])
                results.append((pts, vm, perf_counter() - start))
            points, stress, seconds = zip(*results, strict=True)
            with target.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    size_m=sizes,
                    load_Pa=np.full(len(sizes), plan["traction_pa"]),
                    points_m=np.stack(points),
                    vm_recovered_Pa=np.stack(stress),
                    seconds=seconds,
                    h_m=plan["reference_h_m"],
                    plan_sha256=hashlib.sha256(raw).hexdigest(),
                )
            print(family, len(sizes), flush=True)
        return True

    output = folder / "confirmation.json"
    if output.exists():
        raise FileExistsError(output)
    accepted = True
    final = {}
    for family in FAMILIES:
        chosen = saved["models"][family]
        row = score(
            root,
            family,
            args.seed,
            frozen=chosen["selection_id"],
            reference_plan=hashlib.sha256(raw).hexdigest(),
            **options,
        )
        path = test / f"{family}.npz"
        row["reference_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        accepted &= row["accepted"]
        final[family] = row
        print(family, row["selected"], row["held_out"], flush=True)
    with output.open("x") as stream:
        json.dump(final, stream, indent=2, allow_nan=False)
    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("operators", type=Path)
    parser.add_argument("phase", choices=("freeze", "solve", "confirm"))
    parser.add_argument("--name", default="frozen-ranking")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("Use one new directory name.")
    raise SystemExit(0 if run(args) else 1)
