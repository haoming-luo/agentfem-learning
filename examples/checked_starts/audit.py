# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline arithmetic audit of a checked-starts result. Never import its producer."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ARMS = ("zero", "previous", "coarse", "linear", "gaussian")
POSITIONS = [0.223, 0.289, 0.361, 0.428, 0.497, 0.582, 0.662, 0.774]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    require(
        type(value) in (int, float) and math.isfinite(value) and value >= 0,
        "Expected finite non-negative measurement.",
    )
    return value


def check_solve(s, source):
    """Recompute a fixed RHS stopping gate, including a possible rejected seed."""
    require(s["source"] == source and s["accepted"] is True, "Missing or rejected result.")
    limit = max(1.0e-12, 1.0e-9 * number(s["rhs_norm"]))
    require(s["threshold"] == limit, "Changed stopping criterion.")
    attempts = s["attempts"]
    require(1 <= len(attempts) <= 1 + int(source is not None), "Wrong attempt count.")
    count = 0
    for i, a in enumerate(attempts):
        kind = "provided" if source is not None and not i else "zero_free"
        require(a["initial_guess"] == kind, "Wrong retry order.")
        number(a["initial_residual"])
        require(
            type(a["iterations"]) is int and 0 <= a["iterations"] <= 2000,
            "Invalid iteration count.",
        )
        count += a["iterations"]
        require(type(a["converged_reason"]) is int, "Missing KSP reason.")
        actual = a["final_residual"]
        passed = (
            a["converged_reason"] > 0
            and a["ksp_residual"] is not None
            and number(a["ksp_residual"]) >= 0
            and actual is not None
            and number(actual) <= limit
        )
        require(
            a["accepted"] is passed and passed == (i == len(attempts) - 1),
            "Residual or convergence gate failed.",
        )
    require(count == s["total_iterations"], "Uncharged iteration.")
    return count, len(attempts) - 1


def audit_run(run):
    require(run["n"] == 56 and len(run["rounds"]) == 5, "Study size changed.")
    train = run["training"]
    require(len(train["solves"]) == 11, "Missing snapshot solve.")
    for solve in train["solves"]:
        check_solve(solve, None)
    times = {a: [] for a in ARMS}
    for arm, scale in (("linear", None), ("gaussian", 0.075)):
        model = train[arm]
        require(
            model["rank"] == 8
            and model["cases"] == 11
            and model["length_scale"] == scale
            and model["interpolation"] == arm
            and model["revision"].startswith("sha256:"),
            "Changed POD recipe.",
        )
    require(set(run["summary"]) == set(ARMS), "Missing comparison.")
    for arm in ARMS:
        fine = low = retries = 0
        fields, reactions, normalized = [], [], []
        for r in run["rounds"]:
            require(set(r) == set(ARMS), "Missing arm.")
            block = r[arm]
            require([c["s"] for c in block["cases"]] == POSITIONS, "Changed query order.")
            cost = number(block["setup_seconds"]) + number(block["cleanup_seconds"])
            for i, row in enumerate(block["cases"]):
                cost += sum(
                    number(row[k]) for k in ("rhs_seconds", "seed_seconds", "solve_seconds")
                )
                require(
                    max(number(row[k]) for k in ("field_error", "reaction_error")) <= 1e-6,
                    "Agreement gate failed.",
                )
                fields.append(row["field_error"])
                reactions.append(row["reaction_error"])
                if arm == "coarse":
                    low += check_solve(row["coarse_report"], None)[0]
                    source = "P1:14"
                else:
                    require(row["coarse_report"] is None, "Unexpected coarse solve.")
                    if arm in ARMS[3:]:
                        source = train[arm]["revision"]
                    elif arm == "previous" and i:
                        source = f"previous:{POSITIONS[i - 1]}"
                    else:
                        source = None
                count, retry = check_solve(row["report"], source)
                for report in (row["report"], row["coarse_report"]):
                    if report is not None:
                        normalized.append(
                            report["attempts"][-1]["final_residual"] / report["threshold"]
                        )
                fine += count
                retries += retry
                cold = r["zero"]["cases"][i]["report"]
                require(cold["rhs_norm"] == row["report"]["rhs_norm"], "RHS norm changed.")
            require(
                cost > 0 and math.isclose(cost, block["online_seconds"], rel_tol=1e-12),
                "Uncharged online cost.",
            )
            times[arm].append(cost)
        summary = run["summary"][arm]
        require(
            (max(fields), max(reactions), max(normalized))
            == (
                summary["worst_field"],
                summary["worst_reaction"],
                summary["worst_residual_ratio"],
            ),
            "Missing worst case.",
        )
        require(
            (fine, low, retries)
            == (summary["fine_iterations"], summary["coarse_iterations"], summary["retries"]),
            "Omitted solves.",
        )
        require(
            math.isclose(summary["median_seconds"], median(times[arm]), rel_tol=1e-12),
            "Median changed.",
        )
        require(
            math.isclose(
                summary["median_ratio_vs_zero"],
                median(times["zero"]) / median(times[arm]),
                rel_tol=1e-12,
            ),
            "Speed ratio changed.",
        )
    return times


def audit(path, source):
    from agentfem.provenance import verify_manifest

    raw = path.read_bytes()
    require(verify_manifest(path).verified and raw == path.read_bytes(), "Invalid result seal.")
    data = json.loads(raw)["metadata"]
    require(
        hashlib.sha256(source.read_bytes()).hexdigest() == data["source_sha256"],
        "Source digest mismatch.",
    )
    require(
        data["test"] == POSITIONS
        and len(data["train"]) == 11
        and all(abs(x - (0.2 + 0.06 * i)) < 1e-14 for i, x in enumerate(data["train"])),
        "Sample split changed.",
    )
    opts = data["options"]
    require(
        (opts["ksp_type"], opts["pc_type"], opts["rtol"], opts["atol"], opts["max_it"])
        == ("cg", "jacobi", 1.0e-9, 1.0e-12, 2000),
        "Solver settings changed.",
    )
    require(set(data["runs"]) == {"heat", "elasticity"}, "Missing physics.")
    times = {name: audit_run(run) for name, run in data["runs"].items()}
    faster = {
        arm: all(
            t[arm][i] < t[base][i]
            for t in times.values()
            for base in ARMS[:3]
            for i in range(5)
        )
        for arm in ARMS[3:]
    }
    require(faster == data["consistently_faster"], "Inconsistent speed conclusion.")
    for kind, t in times.items():
        train = data["runs"][kind]["training"]
        for arm in ARMS[3:]:
            seconds = number(train["snapshot_seconds"]) + number(train[arm]["fit_seconds"])
            gain = min(median(t[base]) for base in ARMS[:3]) - median(t[arm])
            # Arithmetic scenario, not a prediction about scaling or new requests.
            batches = math.ceil(seconds / gain) if gain > 0 else None
            print(
                kind,
                arm,
                "preloaded_win",
                faster[arm],
                "offline_seconds",
                seconds,
                "break_even_eight_query_batches",
                batches,
            )
    return faster


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("study.py"))
    args = parser.parse_args()
    audit(args.manifest, args.source)
