"""Review immutable patch evidence offline. Only --exercise executes the model."""

import argparse
import json
from pathlib import Path

from agentfem import learning, provenance
from cyclic_patch.protocol import (
    HARDENING,
    MANIFEST,
    PARAMETERS,
    POLICY,
    WEIGHTS,
    cycle_comparisons,
    review,
)


def archive(path, pin):
    seal = provenance.verify_manifest(path)
    if not seal.verified or seal.seal_id != pin:
        raise ValueError("Missing artifact or wrong cycle manifest pin.")
    record = json.loads(path.read_bytes())
    meta = record["metadata"]
    classic, data = meta["laws"]["j2"], meta["laws"]["learned"]
    learned = data["specification"]
    if not (
        record["name"] == "cyclic_history_comparison"
        and record["status"] == "completed"
        and all(classic[k] == v for k, v in PARAMETERS.items())
        and classic["hardening_modulus"] == HARDENING
        and learned["parameters"] == PARAMETERS
        and data["specification_fingerprint"] == provenance.content_fingerprint(learned)
        and learned["artifact_sha256"].removeprefix("sha256:") == MANIFEST
        and data["runtime"]["weights_sha256"] == WEIGHTS
    ):
        raise ValueError("Unexpected cyclic protocol identity.")
    summary = cycle_comparisons(meta["paths"])
    if summary != meta["comparison"]:
        raise ValueError("Inconsistent comparison.")
    return {"diagnostic_only": True, "comparison": summary}


def exercise(path, pin, bundle, folder):
    # Live demonstration uses an isolated, disposable controller, never the
    # user's project journal. The only new solve repeats this exact protocol.
    import numpy as np
    from agentfem.results import reaction_resultant
    from cyclic_verification import bind, setup
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Exercise the review controller on one rank.")
    material = bind(bundle)
    folder.mkdir(parents=True, exist_ok=False)
    journal = learning.ModelReleases.create(
        folder / "events.sqlite", project=POLICY, policy_id=POLICY
    )
    current = journal.activate_material(path, expected_seal=pin, check=review)
    head = current.require_material(material)
    step, (right, _) = setup(material)
    result = step.solve_result()
    force = float(reaction_resultant(step, on=right, component=0))
    reference = json.loads(path.read_bytes())["metadata"]["cyclic_patch"]["structure"][
        "learned"
    ]["right_n"][-1]
    if not step.last_solve_info.completed_step or not np.isclose(
        force, reference, atol=1e-4, rtol=1e-10
    ):
        raise ValueError("Guarded solve differs from the admitted regression.")
    if current.require_material(material) != head:
        raise ValueError("Release changed.")
    result.add_quantity("reaction", force, unit="N")
    active = current.summary()
    result.metadata["admission"] = active
    output = result.write_manifest(folder / "repeated.json")
    retired = current.withdraw(active["active"], reason="end of local check")
    try:
        retired.require_material(material)
    except PermissionError:
        pass
    else:
        raise AssertionError("Revoked model was not blocked.")
    snapshot = retired.summary()
    (folder / "retired.json").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "repeated": provenance.verify_manifest(output).seal_id,
        "head_during_solve": head,
        "retired_head": retired.head,
        "revoked": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--seal", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cycles", action="store_true")
    mode.add_argument("--exercise", type=Path, nargs=2, metavar=("BUNDLE", "NEW_FOLDER"))
    mode.add_argument("--retired", nargs=2, metavar=("ARCHIVE", "HEAD"))
    args = parser.parse_args()
    if args.cycles:
        output = archive(args.result, args.seal)
    else:
        output = learning.ModelReleases.review_material(
            args.result, expected_seal=args.seal, check=review
        )
        if args.retired:
            snapshot, head = args.retired
            record = learning.ModelReleases.replay(
                json.loads(Path(snapshot).read_bytes()), expected_head=head
            )
            if not (
                record["project"] == record["policy_id"] == POLICY
                and record["active"] is None
                and record["withdrawn"] == [output["model_id"]]
                and len(record["events"]) == 3
                and all(record["events"][1][k] == v for k, v in output.items())
            ):
                raise ValueError("Withdrawal and admission evidence differ.")
            output["revoked"] = True
        if args.exercise:
            output.update(exercise(args.result, args.seal, *args.exercise))
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
