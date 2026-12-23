"""Train on 49 two-hole geometries, monitor only the 18 validation cases."""

import argparse
from pathlib import Path

from agentfem import datasets, extensions, models, studies
from plate_campaign import specification


def train(root, seed):
    output = root / f"gino-{seed}"
    output.mkdir(exist_ok=False)
    extensions.load_extension("agentfem-learning.neuraloperator")
    data = datasets.ScientificFieldDataset.read
    model = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_stress"),
        name="two_hole_unit_tension",
    )
    return model.step(
        target=specification(),
        dataset=data(root / "training" / "fields"),
        validation_dataset=data(root / "validation" / "fields"),
        input_geometry="probes",
        coordinate_system="cartesian",
        coordinate_unit="m",
        latent_shape=(8, 8),
        n_modes=(4, 4),
        hidden_channels=16,
        n_layers=2,
        input_radius=0.3,
        output_radius=0.3,
        epochs=180,
        batch_size=7,
        seed=seed,
        device="cpu",
        learning_rate=0.002,
        patience=35,
        relative_l2_tolerance=0.1,
        progress=True,
        output=output,
    ).solve_result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(train(args.root, args.seed).format())
