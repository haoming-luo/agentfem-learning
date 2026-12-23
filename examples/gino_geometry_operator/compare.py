"""Same-grid baselines. Compare only on the fixed, held-out widths."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from agentfem import datasets
from neuralop.models import FNO

from agentfem_learning.neural_operators import load_operator


def features(data):
    return np.column_stack(
        (data.parameters["plate_width"], data.fields["heat_source"][:, 0] / 1e5)
    )


def compare(root):
    def read(name):
        return datasets.ScientificFieldDataset.read(root / name / "manifest.json")

    train, val = read("training_dataset"), read("validation_dataset")
    x, z = features(train), features(val)
    if set(x[:, 0]) & set(z[:, 0]):
        raise ValueError("Validation widths must be unseen.")
    y = train.fields["temperature_rise"][:, 0]
    ref = val.fields["temperature_rise"][:, 0]

    def domain(request):
        widths = request["parameters"]["plate_width"]
        return bool(np.all((widths >= 0.75) & (widths <= 1.25)))

    query_test = read("query_test_dataset")
    operator = load_operator(
        root / "training/result.json", domain=domain,
        expected_partitions={
            "training": train.fingerprint,
            "validation": val.fingerprint,
            "test": query_test.fingerprint,
        },
    )

    def gino():
        return operator.predict(
            {"heat_source": val.fields["heat_source"]},
            parameters={"plate_width": z[:, 0]},
            input_geometry=val.coordinates["source_points"],
            output_queries=val.coordinates["response_points"],
            output_shapes={"temperature_rise": (len(z), 1, ref.shape[1])},
        ).outputs["temperature_rise"][:, 0]

    torch.manual_seed(42)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, y.shape[1])
    ).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    scale = np.max(np.abs(y))
    for _ in range(500):
        opt.zero_grad()
        loss = (
            (net(torch.tensor(x, dtype=torch.double)) - torch.tensor(y / scale)).square().mean()
        )
        loss.backward()
        opt.step()
    net.eval()

    def mlp():
        with torch.no_grad():
            return net(torch.tensor(z, dtype=torch.double)).numpy() * scale

    # POD projection plus affine interpolation of reduced coefficients.
    _, _, basis = np.linalg.svd(y, full_matrices=False)
    modes = basis[:3]
    weights = np.linalg.lstsq(np.c_[np.ones(len(x)), x], y @ modes.T, rcond=None)[0]

    def pod():
        return np.c_[np.ones(len(z)), z] @ weights @ modes

    # Registered 6x6 grid only. Width is a constant second input channel.
    def grid(features):
        arr = features[:, 1:].reshape(-1, 6, 6)
        channels = np.stack([arr, np.broadcast_to(features[:, :1, None], arr.shape)], axis=1)
        return torch.tensor(channels, dtype=torch.float32)

    torch.manual_seed(42)
    fourier = FNO(n_modes=(3, 3), in_channels=2, out_channels=1, hidden_channels=16, n_layers=2)
    opt = torch.optim.Adam(fourier.parameters(), lr=0.002)
    inputs, queries = grid(x), grid(z)
    target = torch.tensor(y / scale, dtype=torch.float32)
    for _ in range(240):
        opt.zero_grad()
        loss = (fourier(inputs).flatten(1) - target).square().mean()
        loss.backward()
        opt.step()
    fourier.eval()

    def fno():
        with torch.no_grad():
            return fourier(queries).flatten(1).numpy() * scale

    report = {}
    for name, predict in (("pod_linear", pod), ("mlp", mlp), ("fno", fno), ("gino", gino)):
        pred = predict()
        times = []
        for _ in range(10):
            start = perf_counter()
            predict()
            times.append(perf_counter() - start)
        diff = pred - ref
        report[name] = {
            "relative_l2": float(np.linalg.norm(diff) / np.linalg.norm(ref)),
            "worst_case_l2": float(
                max(np.linalg.norm(diff, axis=1) / np.linalg.norm(ref, axis=1))
            ),
            "worst_peak_error_K": float(max(abs(pred.max(axis=1) - ref.max(axis=1)))),
            "warm_batch_ms": float(1e3 * np.median(times)),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(compare(parser.parse_args().root), indent=2, allow_nan=False))
