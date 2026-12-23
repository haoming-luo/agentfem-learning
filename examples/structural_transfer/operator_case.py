"""Run one GINO per structural family; label comparisons are diagnostic only."""

import argparse
from pathlib import Path

import numpy as np
from agentfem import datasets, extensions, learning, models, studies


def partitions(root, family):
    train_dir, ref_dir = (
        ("fine", "refined_mesh") if family == "bracket" else ("structures", "fine")
    )

    def encoding(name, role, unit):
        return learning.FieldEncoding(
            name=name,
            role=role,
            unit=unit,
            representation="point_samples",
            shape=(1, 192),
            mesh_policy="registered_mesh_family",
        )

    load = encoding("nominal_load", "input", "Pa")
    stress = encoding("recovered_vm", "output", "Pa")

    def dataset(folder, partition):
        with np.load(root / folder / f"{family}.npz") as d:
            widths = d["size_m"]
            groups, idx = np.unique(widths, return_inverse=True)
            if len(groups) != 21:
                raise ValueError("Expected all 21 geometries.")
            mask = (idx % 2 == 0) if partition == "train" else (idx % 4 == 1)
            selected = d["load_Pa"][mask]
            values = np.broadcast_to(selected[:, None, None], (len(selected), 1, 192)).copy()
            return datasets.ScientificFieldDataset(
                case_ids=tuple(
                    f"{family}-{w:.10f}-{p}"
                    for w, p in zip(widths[mask], selected, strict=True)
                ),
                encodings=(load, stress),
                fields={
                    "nominal_load": values,
                    "recovered_vm": d["vm_recovered_Pa"][mask, None, :],
                },
                parameters={"size_m": widths[mask]},
                coordinates={"probes": d["points_m"][mask]},
                metadata={
                    "coordinate_system": "cartesian",
                    "coordinate_unit": "m",
                    "family": family,
                    "mesh_size_m": float(d["h_m"]),
                },
                name=f"{family}_{partition}",
            )

    training = dataset(train_dir, "train")
    validation = dataset(ref_dir, "validation")
    if set(training.parameters["size_m"]) & set(validation.parameters["size_m"]):
        raise ValueError("Geometry overlap.")
    return training, validation, load, stress


def train(root, family, epochs, seed, output):
    training, validation, load, stress = partitions(root, family)
    spec = learning.NeuralOperatorSpec(
        architecture="gino",
        inputs=(load,),
        outputs=(stress,),
        boundary_encoding=f"fixed supports and traction pattern for {family}; broadcast nominal magnitude",
        parameter_inputs=("size_m",),
        required_checks=("held_out_field_error", "geometry_transfer"),
    )
    model = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_stress"),
        name=f"{family}_stress_operator",
    )
    return model.step(
        target=spec,
        dataset=training,
        validation_dataset=validation,
        input_geometry="probes",
        coordinate_system="cartesian",
        coordinate_unit="m",
        latent_shape=(8, 8),
        n_modes=(4, 4),
        hidden_channels=16,
        n_layers=2,
        # A Cartesian latent lattice spans empty space inside the annulus
        # and above the horizontal leg. Cover those nodes explicitly.
        input_radius={"plate": 0.3, "pipe": 0.90, "bracket": 1.0}[family],
        output_radius=0.3,
        epochs=epochs,
        batch_size=4,
        seed=seed,
        device="cpu",
        learning_rate=0.002,
        patience=35,
        relative_l2_tolerance=0.1,
        progress=True,
        output=output / family,
    ).solve_result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--family", choices=("plate", "pipe", "bracket"))
    args = parser.parse_args()
    extensions.load_extension("agentfem-learning.neuraloperator")
    for family in [args.family] if args.family else ("plate", "pipe", "bracket"):
        result = train(args.root, family, args.epochs, args.seed, args.output)
        print(result.format(), flush=True)
