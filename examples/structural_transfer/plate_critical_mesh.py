"""Independently refine the prespecified subset, without reselecting or rerouting."""

import argparse
import json
from pathlib import Path

import numpy as np
from case import solve
from plate_bands import digest, geometry_ids, save
from plate_critical import prepare
from plate_screen import probe_positions


def run(root, calibration, earlier, output):
    protocol, _, plan = prepare(root, calibration, earlier)
    if json.loads((output / "plan.json").read_bytes()) != plan:
        raise ValueError("Not the frozen design")
    mesh = output / "refinement"
    mesh.mkdir()
    save(
        mesh / "source.json",
        {
            "plan_sha256": digest(output / "plan.json"),
            "source": digest(Path(__file__)),
            "solver": digest(Path(__file__).with_name("case.py")),
            "scope": "Sensitivity to h/2 only; not continuum certification.",
        },
    )
    for point in plan["refine"]:
        r, d = point
        x, u, vm = solve("plate", r, protocol["load_Pa"], h=plan["refinement_h"], spacing=d)
        np.testing.assert_allclose(x, probe_positions(*point)[0], rtol=0, atol=1e-14)
        if np.min(vm) < 0 or u[:, 0].mean() <= 0:
            raise ValueError("Invalid fine solution")
        save(
            mesh / (geometry_ids([point])[0] + ".json"),
            {
                "geometry": point,
                "u": u.T.tolist(),
                "vm": vm[None].tolist(),
                "reference_Pa": float(vm.max()),
            },
        )
        print(point, float(vm.max()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "calibration", "earlier", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
