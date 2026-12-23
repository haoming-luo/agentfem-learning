# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Switch live rod surrogates under one policy, then rehearse withdrawal."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning, provenance, results

from agentfem_learning.reduced import PODInterpolator


def problem():
    return learning.FieldSignature(
        layout="rod-length-1m:65-increasing-x:flux-100:linear-k-v1",
        inputs=(learning.FieldEncoding("a", "input", "1", shape=()),),
        outputs=(
            learning.FieldEncoding(
                "rise", "output", "K", shape=(65,), representation="point_samples"
            ),
        ),
    )


def inputs(ids):
    return {"a": np.array(ids, dtype=float) / 10_000}


def reference(ids):
    # k(x)=10(1+a*x/L), k T'=100 W/m², T(0)=0, L=1 m.
    q = inputs(ids)
    a = q["a"][:, None]
    x = np.linspace(0, 1, 65)
    return ids, q, {"rise": 10 * np.log1p(a * x) / a}


def review(signature, generation):
    # Two fixed recipes. Disjoint prospective and calibration groups.
    parts = {
        "training": tuple(map(str, range(200, 4201, 500 if generation == 1 else 250))),
        "validation": ("355", "1615", "3315") if generation == 1 else ("323", "1973", "3943"),
        "calibration": tuple(str(265 + generation * 41 + 127 * i) for i in range(29)),
        "test": tuple(str(392 + generation * 9 + 151 * i) for i in range(24)),
    }
    _, q, y = reference(parts["training"])
    pod = PODInterpolator.fit(q["a"], y["rise"], rank=generation + 1)
    # A deployment revision names actual model content and binding recipe.
    recipe = {"recipe": "unit-rod-pod-v1", "fit": pod.summary()}
    model = signature.bind(
        lambda row: {"rise": pod(row["a"])},
        signature=signature,
        revision=provenance.content_fingerprint(recipe),
    )
    protocol = {
        "training_ids": parts["training"],
        "validation": reference(parts["validation"]),
        "calibration_ids": parts["calibration"],
        "test_ids": parts["test"],
        "partition_inputs": {k: inputs(v) for k, v in parts.items()},
        "limits": {"rise": {"worst_l2": 0.002, "peak_relative": 0.002}},
        "objective": ("rise", "worst_l2"),
        "coverage": 0.9,
        "load_calibration": reference,
    }
    candidates = {"pod": model}
    frozen = learning.evaluate_fields(candidates, **protocol)
    if frozen["status"] != "frozen":
        raise RuntimeError(frozen["status"])
    confirmed = learning.evaluate_fields(
        candidates,
        **protocol,
        expected_plan=frozen["plan_id"],
        load_test=reference,
    )
    if confirmed["accepted"] is not True:
        raise RuntimeError(confirmed["status"])
    return model, recipe, confirmed


def check(q, outputs):
    field = outputs["rise"][0]
    return abs(field[0]) <= 1e-12 and np.all(np.diff(field) > 0)


def run(directory):
    if not hasattr(learning, "ModelReleases"):
        raise RuntimeError(
            "feature_missing: ModelReleases requires the paired development core"
        )
    directory.mkdir(exist_ok=False, parents=True)
    spec = problem()
    archive = []
    results_by_id = {}
    models = [review(spec, version) for version in (1, 2)]
    policy = "rod-domain-.02-.42:positive-gradient:zero-origin:v1"
    initial = learning.ModelReleases.create(
        directory / "project.sqlite",
        project="rod-demo",
        policy_id=policy,
    )
    request = {"a": np.array([0.1173])}

    def use(channel, reviewed):
        model, recipe, evaluation = reviewed
        # The reviewer is local in this rehearsal. In deployment obtain the
        # expected pin from an independent, trusted decision record.
        pin = evaluation["evaluation_id"]
        channel = channel.activate_fields(evaluation, expected_evaluation=pin)
        decision = channel.route(
            request,
            model=model,
            domain=lambda q: 0.02 <= q["a"][0] <= 0.42,
            check=check,
        )
        if decision.status != "direct":
            raise RuntimeError(decision.reason)
        results_by_id[pin] = {"recipe": recipe, "evaluation": evaluation}
        archive.append(
            {
                "decision": decision.summary(),
                "rise_K": decision.prediction.outputs["rise"][0].tolist(),
            }
        )
        return channel

    first = use(initial, models[0])
    second = use(first, models[1])
    paused = second.withdraw(models[1][0].model_id, reason="planned withdrawal drill")
    if paused.summary()["active"] is not None:
        raise RuntimeError("Unexpected automatic switch")
    restored = use(paused, models[0])
    if archive[0]["rise_K"] != archive[2]["rise_K"]:
        raise RuntimeError("Unexpected response after rollback")
    publication = results.SimulationResult(
        "rod-release-drill",
        metadata={
            "releases": restored.summary(),
            "reviews": results_by_id,
            "request": {"a": float(request["a"][0])},
            "answers": archive,
        },
    )
    manifest = publication.write_manifest(directory / "result.json")
    receipt = provenance.verify_manifest(manifest)
    if not receipt.verified:
        raise RuntimeError(receipt.issues)
    return {"head": restored.head, "seal": receipt.seal_id}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(run(parser.parse_args().directory)))
