"""Resume two-parameter FEM cases and assemble registered probe fields."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from agentfem import campaigns, datasets, learning
from case import solve

from agentfem_learning.neural_operators import NeuralOperatorCampaignAdapter


def design(partition):
    if partition == "challenge":
        # Equal allocation across radius bands, deliberately NOT the uniform calibration law.
        rng = np.random.Generator(np.random.PCG64(6121801))
        return sorted(
            (float(r), float(d))
            for lo, hi in ((0.15, 0.2), (0.2, 0.3), (0.3, 0.35))
            for r, d in rng.uniform([lo, 1.0], [hi, 1.6], size=(16, 2))
        )
    if partition in ("calibration", "prospective"):
        # Independent streams, same distribution. Never used for model selection.
        seed, size = {"calibration": (6121701, 64), "prospective": (6121702, 40)}[partition]
        rng = np.random.Generator(np.random.PCG64(seed))
        return sorted(map(tuple, rng.uniform([0.15, 1.0], [0.35, 1.6], size=(size, 2))))
    if partition == "training":
        return [(r, d) for r in np.linspace(0.15, 0.35, 7) for d in np.linspace(1.0, 1.6, 7)]
    if partition == "paired":
        # 4 x 4 nested high-fidelity anchors, identical probe locations.
        return [
            pair for i, pair in enumerate(design("training"))
            if (i // 7) % 2 == 0 and (i % 7) % 2 == 0
        ]
    if partition == "confirmation":
        # Previously unused cells; distinct from validation and prior test.
        return [
            (0.15 + (i + 0.5) / 30, 1 + (j + 0.5) / 10)
            for i in range(6)
            for j in range(6)
            if (i + j) % 2 == 1
        ]
    if partition == "regional":
        # A different radius/spacing offset in every cell on the other diagonal.
        return [
            (0.15 + (i + 0.8) / 30, 1 + (j + 0.2) / 10)
            for i in range(6)
            for j in range(6)
            if (i + j) % 2 == 1
        ]
    offset = {"validation": 0.25, "test": 0.75}[partition]
    # Shift both coordinates away from grid lines; retain domain coverage.
    return [
        (0.15 + (i + offset) / 30, 1 + (j + offset) / 10)
        for i in range(6)
        for j in range(6)
        if (i + j) % 2 == 0
    ]


def extract(case, outcome):
    path = Path(outcome.artifacts["probes"])
    with np.load(path, allow_pickle=False) as arrays:
        if (
            arrays["radius"] != case.parameters["radius"]
            or arrays["spacing"] != case.parameters["spacing"]
        ):
            raise ValueError("Case and sample geometry disagree.")
        return datasets.FieldCaseData(
            fields={
                "nominal": np.full((1, 192), 1e6),
                "vm": arrays["vm"][None, :],
                "u": arrays["u"].T,
            },
            coordinates={"probes": arrays["points"]},
        )


def field(name, role, unit, channels=1):
    return learning.FieldEncoding(
        name=name,
        role=role,
        unit=unit,
        shape=(channels, 192),
        representation="point_samples",
        mesh_policy="registered_mesh_family",
    )


def specification():
    return learning.NeuralOperatorSpec(
        architecture="gino",
        inputs=(field("nominal", "input", "Pa"),),
        outputs=(field("vm", "output", "Pa"), field("u", "output", "m", 2)),
        parameter_inputs=("radius", "spacing"),
        boundary_encoding="fixed left, unit tensile traction on right (1 MPa)",
        required_checks=("held_out_field_error", "geometry_transfer"),
    )


def run(root, partition):
    folder = (root / partition).resolve()
    storage = str(folder / "probes")
    Path(storage).mkdir(parents=True, exist_ok=True)
    h = 0.035 if partition == "training" else 0.0175

    def evaluate(values):
        r, d = values["radius"], values["spacing"]
        points, u, vm = solve("plate", r, 1e6, h=h, spacing=d)
        # Content-addressed files keep previous runs intact on interruption.
        with tempfile.NamedTemporaryFile(dir=storage, suffix=".npz", delete=False) as stream:
            np.savez_compressed(stream, radius=r, spacing=d, points=points, u=u, vm=vm)
        tmp = Path(stream.name)
        path = tmp.with_name(hashlib.sha256(tmp.read_bytes()).hexdigest() + ".npz")
        tmp.replace(path)
        return campaigns.CaseOutcome(
            outputs={"probe_max": float(vm.max())}, artifacts={"probes": str(path)}
        )

    space = campaigns.ParameterSpace.create(
        campaigns.RealParameter("radius", 0.15, 0.35, unit="m"),
        campaigns.RealParameter("spacing", 1.0, 1.6, unit="m"),
    )
    campaign = campaigns.create(
        name=f"two_hole_{partition}",
        parameter_space=space,
        outputs=(datasets.Quantity("probe_max", unit="Pa"),),
        evaluate=evaluate,
        scientific_inputs={
            "solver_source": Path(__file__).with_name("case.py"),
            "h_m": h,
            "traction_Pa": 1e6,
            "element": "P2",
            "stress": "P1 projection",
        },
    )
    sampling = campaigns.explicit(
        space, tuple({"radius": r, "spacing": d} for r, d in design(partition))
    )
    report = campaign.run(sampling, output_directory=folder)
    if report.failed:
        raise RuntimeError(next(r.error_message for r in report.records if not r.successful))
    adapter = NeuralOperatorCampaignAdapter(
        specification=specification(),
        extract=extract,
        coordinate_names=("probes",),
        metadata={"coordinate_system": "cartesian", "coordinate_unit": "m", "family": "plate"},
    )
    data = adapter.assemble(report, minimum_cases=len(design(partition)))
    manifest = data.write(folder / "fields")
    restored = datasets.ScientificFieldDataset.read(manifest)
    if restored.fingerprint != data.fingerprint:
        raise ValueError("Field dataset round trip failed.")
    return {
        "partition": partition,
        "count": data.case_count,
        "reused": sum(r.reused for r in report.records),
        "fingerprint": data.fingerprint,
        "complete": report.scientific_inputs["complete"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "partition", choices=(
            "training", "validation", "test", "paired", "confirmation", "regional",
            "calibration", "prospective", "challenge",
        )
    )
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.partition)))
