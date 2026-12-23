"""Post-hoc stability check of the frozen bracket winner, never model selection."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from case import solve
from rank import fit, read


def audit(root, experiment):
    raw = (experiment / "selection.json").read_bytes()
    plan = json.loads(raw)
    for file, expected in plan["sources"].items():
        if hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen recipe changed.")
    result = json.loads((experiment / "confirmation.json").read_bytes())["bracket"]
    source = experiment / "references" / "bracket.npz"
    if (
        result["selection_id"] != plan["models"]["bracket"]["selection_id"]
        or result["reference_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
        or result["selected"] != "mlp"
    ):
        raise ValueError("Expected the confirmed bracket MLP and its original reference.")
    train, labels, _ = read(root / "fine" / "bracket.npz", "training")
    request, original, _ = read(source, "blind")
    prediction = fit("mlp", train, labels, plan["seed"])(request)
    metrics = learning.sampled_field_errors(original, prediction)["all"]
    if metrics != result["held_out"]["metrics"]["stress_MPa"]:
        raise ValueError("Could not reproduce original errors.")
    sizes, loads, probes = request
    rows = []
    for i, (size, load) in enumerate(zip(sizes, loads, strict=True)):
        refs = [original[i]]
        for h in (0.00875, 0.005):
            points, _, stress = solve("bracket", size, load * 1e6, h)
            np.testing.assert_allclose(points, probes[i], rtol=0, atol=1e-12)
            refs.append(stress / 1e6)
        j = int(abs(prediction[i] - refs[-1]).argmax())

        def score(a, b):
            return learning.sampled_field_errors(a[None, :], b[None, :])["all"]

        row = {
            "size_m": size,
            "location_m": probes[i, j].tolist(),
            "corner_distance_m": float(np.linalg.norm(probes[i, j] - size)),
            "at_worst_probe_MPa": {
                "prediction": float(prediction[i, j]),
                "references": [float(s[j]) for s in refs],
            },
            "mesh": [score(refs[k], refs[k - 1]) for k in (1, 2)],
            "prediction": [score(s, prediction[i]) for s in refs],
            "refined_fields_MPa": [s.tolist() for s in refs[1:]],
        }
        rows.append(row)
        print(
            size, row["mesh"][-1]["worst_l2"], row["prediction"][-1]["worst_linf"], flush=True
        )
    return {
        "scope": "post hoc reference sensitivity; original approval not changed",
        "selection_id": result["selection_id"],
        "mesh_m": [0.0175, 0.00875, 0.005],
        "cases": rows,
        "max_mesh_l2": max(r["mesh"][-1]["worst_l2"] for r in rows),
        "max_sample_l2": max(r["prediction"][-1]["worst_l2"] for r in rows),
        "max_sample_linf": max(r["prediction"][-1]["worst_linf"] for r in rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    experiment = args.root / "frozen-ranking"
    output = experiment / "bracket-sensitivity.json"
    if output.exists():
        raise FileExistsError(output)
    evidence = audit(args.root, experiment)
    with output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
    raise SystemExit(0 if evidence["max_mesh_l2"] <= 0.01 else 1)
