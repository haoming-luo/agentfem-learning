# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Pull sampled fields back to a common plate, then learn in that chart."""

import argparse
from pathlib import Path

import numpy as np
from agentfem import datasets, extensions, learning, models, studies
from plate_compare import partition
from plate_screen import probe_positions
from plate_workbench import problem


def specification():
    return learning.NeuralOperatorSpec(
        architecture="gino",
        inputs=(
            learning.FieldEncoding(
                "probe_shift",
                "input",
                "m",
                ("x", "y"),
                shape=(2, 192),
                representation="point_samples",
                mesh_policy="registered_mesh_family",
                metadata={"meaning": "target minus reference probe positions, before loading"},
            ),
        ),
        outputs=problem().outputs,
        parameter_inputs=("radius", "spacing"),
        boundary_encoding="fixed left, 1 MPa traction on right; registered chart r=.25 d=1.30",
        required_checks=("held_out_field_error",),
    )


def coordinates(params, points):
    """Verify the physical registration before computing chart features."""
    params = np.asarray(params)
    if (
        params.ndim != 2
        or params.shape[1] != 2
        or len(params) == 0
        or not np.all((params >= [0.15, 1.0]) & (params <= [0.35, 1.60]))
    ):
        raise ValueError("Expected in-domain radius and spacing in metres.")
    expected = np.concatenate([probe_positions(r, d) for r, d in params])
    if expected.shape != points.shape or not np.allclose(points, expected, atol=1e-12, rtol=0):
        raise ValueError("Wrong probe registration.")
    chart = np.broadcast_to(probe_positions(0.25, 1.30), points.shape)
    return {
        "probe_shift": (points - chart).transpose(0, 2, 1),
        "chart": chart.transpose(0, 2, 1),
        "radius": params[:, 0],
        "spacing": params[:, 1],
    }


def dataset(root, name):
    source, (ids, (params, points), fields) = partition(root, name)
    spec = specification()
    x = coordinates(params, points)
    return datasets.ScientificFieldDataset(
        case_ids=tuple(ids),
        encodings=spec.inputs + spec.outputs,
        fields={"probe_shift": x["probe_shift"], **fields},
        coordinates={"chart": x["chart"].swapaxes(1, 2)},
        parameters={k: x[k] for k in spec.parameter_inputs},
        name=f"plate_chart_{name}",
        metadata={
            "coordinate_system": "cartesian",
            "coordinate_unit": "m",
            "source_fingerprint": source,
            "parameter_units": {"radius": "m", "spacing": "m"},
        },
    )


def train(root, output, *, seed, centering):
    training = dataset(root, "training")
    validation = dataset(root, "validation")
    output.mkdir(parents=True, exist_ok=False)
    model = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_stress"),
        name="two_hole_registered",
    )
    return model.step(
        target=specification(),
        dataset=training,
        validation_dataset=validation,
        input_geometry="chart",
        coordinate_system="cartesian",
        coordinate_unit="m",
        latent_shape=(8, 8),
        n_modes=(4, 4),
        hidden_channels=16,
        n_layers=2,
        input_radius=0.30,
        output_radius=0.30,
        epochs=180,
        batch_size=7,
        seed=seed,
        device="cpu",
        learning_rate=0.002,
        patience=35,
        relative_l2_tolerance=0.10,
        progress=True,
        output=output,
        output_centering=centering,
    ).solve_result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--centering", choices=("channel", "registered"), required=True)
    args = parser.parse_args()
    extensions.load_extension("agentfem-learning.neuraloperator")
    print(train(args.root, args.output, seed=args.seed, centering=args.centering).format())
