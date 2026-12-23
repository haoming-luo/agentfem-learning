"""Independent HEM320 flange specimens. Compare two uniaxial plasticity laws."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from agentfem_learning.learned_constitutive import (
    ExperimentalUniaxialHistory,
    compare_histories,
)


def stress_history(strain, parameters):
    """Uniaxial backward-Euler return with linear isotropic/kinematic hardening (MPa)."""
    young, initial, isotropic, kinematic = parameters
    plastic = accumulated = 0.0
    stress = np.empty(len(strain))
    for i, total in enumerate(strain):
        trial = young * (total - plastic)
        relative = trial - kinematic * plastic
        excess = abs(relative) - initial - isotropic * accumulated
        if excess > 0:
            increment = excess / (young + isotropic + kinematic)
            plastic += np.copysign(increment, relative)
            accumulated += increment
        stress[i] = young * (total - plastic)
    return stress * 1e6


PARTITIONS = {
    "fit": ["LP3_S1_C", "LP4_S1_C"],
    "validation": ["LP3_S2_C", "LP5_S1_C"],
    "held_out": ["LP3_S3_C", "LP6_S1_C"],
}


def load_samples(
    root, *, specimen_ids=None, travel_limit=0.028, source="HEM320 flange", series=None,
    use_index=False, coordinate="time_s",
):
    if coordinate not in ("time_s", "sample_index"):
        raise ValueError("Specify time_s or sample_index.")
    index = root / "Overall_Summary_2022-08-30_v1-0-0.csv"
    archive = root / "Clean_Data_v1-0-0.zip"
    for file, digest in [
        (index, "15411d5b67ffc6c87da78aa388f586b7"),
        (archive, "fece95a8a88c54f39ef9ffc518922b31"),
    ]:
        checksum = hashlib.md5(usedforsecurity=False)
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Zenodo file checksum mismatch: {file.name}")
    with index.open(encoding="utf-8-sig") as stream:
        entries = {}
        for row in csv.DictReader(stream):
            if row["source"] == source and (
                series is None or series in Path(row["file"]).parts
            ):
                identifier = row["hidden_index"] if use_index else row["id"]
                if not identifier or identifier in entries:
                    raise ValueError(f"Ambiguous specimen IDs for {source}.")
                entries[identifier] = row
    samples = []
    with zipfile.ZipFile(archive) as z:
        default = PARTITIONS["fit"] + PARTITIONS["validation"]
        for name in default if specimen_ids is None else specimen_ids:
            row = entries[name]
            raw = z.read(row["file"])
            rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
            strain = np.array([float(r["e_true"]) for r in rows])
            strain -= strain[0]
            # Contiguous prefix only; bound total strain travel, not stress labels.
            travel = np.cumsum(abs(np.diff(strain, prepend=0.0)))
            stop = np.flatnonzero((travel > travel_limit) | (abs(strain) > 0.02))
            n = int(stop[0]) if stop.size else len(strain)
            if n < 3:
                raise ValueError(f"Too few admissible data for {name}.")
            if coordinate == "time_s" and "Time[s]" not in rows[0]:
                raise ValueError("Time unavailable. Only rate-independent studies can use sample_index.")
            t = (np.arange(n, dtype=float) if coordinate == "sample_index"
                 else np.array([float(r["Time[s]"]) for r in rows[:n]]))
            stress = np.array([float(r["Sigma_true"]) for r in rows[:n]]) * 1e6
            samples.append(
                ExperimentalUniaxialHistory(
                    name,
                    t,
                    strain[:n],
                    stress - stress[0],
                    "doi:10.5281/zenodo.6965147",
                    hashlib.sha256(raw).hexdigest(),
                    "CC-BY-4.0",
                    {"specimen_id": row["id"] or name, "path": row["file"],
                     "total_points": len(rows), "coordinate": coordinate},
                )
            )
    return samples


def fixed_denim(bundle):
    from agentfem import extensions, materials
    from case import specification

    from agentfem_learning.learned_constitutive import (
        run_small_strain_material_history,
        uniaxial_stress_free_path,
    )

    extensions.load_extension("agentfem-learning.learned-constitutive")
    spec = specification(bundle.resolve())
    material = materials.learned(spec)

    def predict(time, strain):
        # Stress labels never enter the predictor, including path reduction.
        path = uniaxial_stress_free_path(
            ExperimentalUniaxialHistory(
                "control",
                time,
                strain,
                np.zeros_like(strain),
                "strain-only",
                hashlib.sha256(strain.tobytes()).hexdigest(),
                "CC-BY-4.0",
            )
        )
        result = run_small_strain_material_history(material, path, control_tolerance=1e-9)
        if not result.accepted:
            raise ValueError(f"DENIM path not accepted: {result.summary()}")
        return result.stress[:, 0, 0]

    return predict, spec.summary()


def fit_diagnostics(result):
    """Local sensitivity only; normalized columns isolate collinearity from units."""
    norms = np.linalg.norm(result.jac, axis=0)
    normalized = result.jac / np.where(norms == 0, 1.0, norms)
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.linalg.matrix_rank(normalized))
    return {
        "parameter_order": ["E", "Y", "H", "C", "gamma"][: len(norms)],
        "normalized_singular_values": singular.tolist(),
        "rank": rank,
        "condition_number": float(singular[0] / singular[-1]) if rank == len(norms) else None,
        "column_norms": norms.tolist(),
        "active_bounds": result.active_mask.tolist(),
        "cost": float(result.cost),
        "function_evaluations": int(result.nfev),
    }


def compare(samples, bundle=None, *, load_held_out=None):
    fitted = {}
    diagnostics = {}

    def factory(name):
        def fit(rows):
            def parameters(x):
                return [*x, 0.0] if len(x) == 3 else list(x)

            def residual(x):
                return np.concatenate(
                    [
                        (stress_history(r.strain, parameters(x)) - r.stress)
                        / (1e6 * np.sqrt(r.point_count))
                        for r in rows
                    ]
                )

            count = 3 if name == "isotropic" else 4
            result = least_squares(
                residual,
                [200000, 400, 1000, 1000][:count],
                bounds=([120000, 100, 0, 0][:count], [260000, 900, 30000, 30000][:count]),
                x_scale="jac",
            )
            if not result.success:
                raise RuntimeError(result.message)
            fitted[name] = parameters(result.x)
            diagnostics[name] = fit_diagnostics(result)
            return lambda t, strain: stress_history(strain, fitted[name])

        return fit

    candidates = {name: factory(name) for name in ("isotropic", "combined")}
    if bundle is not None:
        predict, identity = fixed_denim(bundle)
        candidates["frozen_denim"] = lambda training: predict
    report = compare_histories(
        samples,
        candidates,
        **PARTITIONS,
        load_held_out=load_held_out,
        tolerance=0.05,
    )
    report["parameters_MPa_E_Y_H_C"] = fitted
    report["fit_diagnostics"] = diagnostics
    if bundle is not None:
        report["frozen_candidate"] = identity
    report["scope"] = (
        "uniaxial linear hardening; contiguous prefixes only; not DENIM calibration"
    )
    report["points"] = {r.sample_id: r.point_count for r in samples}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--bundle", type=Path)
    args = p.parse_args()
    report = compare(
        load_samples(args.root),
        args.bundle,
        load_held_out=lambda ids: load_samples(args.root, specimen_ids=ids),
    )
    encoded = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    print(report["selected"], report["held_out"], report["stress_gate_passed"])
    raise SystemExit(0 if report["stress_gate_passed"] else 1)
