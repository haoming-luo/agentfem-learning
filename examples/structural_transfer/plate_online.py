"""One timing block of an installed, previously evaluated plate predictor.

Use a fresh process for each arm. Only the guarded arm uses the fitted data.
This is an internal study driver, not a general-purpose decision criterion.
"""

import argparse
import hashlib
import json
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from agentfem import learning, provenance
from case import solve
from plate_decision_review import classify
from plate_screen import probe_positions
from plate_workbench import positions, problem

THRESHOLD = 3.6e6
MEDIUM, FINE = 0.0175, 0.011


def query(radius, spacing):
    return {
        "radius": np.array([radius]),
        "spacing": np.array([spacing]),
        "probes": probe_positions(radius, spacing).transpose(0, 2, 1),
    }


def load_selected(folder):
    """No upstream ranking, test fields or candidate search during deployment."""
    from agentfem import datasets
    from plate_challenge import reflect_average
    from plate_compare import grid_predictor, partition

    from agentfem_learning.neural_operators import paired_field_differences

    evidence = json.loads((folder / "calibration.json").read_bytes())
    pinned = evidence.pop("plan_id")
    if (
        evidence.pop("status") != "frozen"
        or provenance.content_fingerprint(evidence) != pinned
        or evidence["selection"]["selected"] != "symmetric"
    ):
        raise ValueError("Invalid frozen plan")
    read = datasets.ScientificFieldDataset.read
    coarse = read(folder / "training" / "fields")
    fine = read(folder / "paired" / "fields")
    delta = paired_field_differences(
        coarse,
        fine,
        assumption="same plate, elastic law, material probes and 1 MPa traction; h halved",
    )
    coarse_id, training = partition(folder, "training")
    fine_id, anchors = partition(folder, "paired")
    if coarse_id != coarse.fingerprint or fine_id != fine.fingerprint:
        raise ValueError("Changed fitted data")
    revision = provenance.content_fingerprint(
        {"recipe": "symmetric:v1", "training": coarse_id, "anchors": fine_id}
    )
    spec = problem()
    interpolate = grid_predictor(training, "linear")
    order = np.lexsort((delta.parameters["spacing"], delta.parameters["radius"]))
    correction = grid_predictor(
        (*anchors[:2], {k: delta.fields["delta_" + k][order] for k in ("vm", "u")}),
        "linear",
    )

    def predict(q):
        x = positions(q)
        base, change = interpolate(x), correction(x)
        return reflect_average(x, {k: base[k] + change[k] for k in base})

    model = spec.bind(predict, revision=revision, signature=spec)
    calibration = evidence["calibration"]
    if model.model_id != calibration["model_id"] or spec.summary() != evidence["signature"]:
        raise ValueError("Deployment model or sampling contract changed")
    return model, calibration


def primary(q, h):
    params, probes = positions(q)
    radius, spacing = params[0]
    points, u, vm = solve("plate", radius, 1e6, h=h, spacing=spacing)
    np.testing.assert_allclose(points, probes[0], atol=1e-12, rtol=0)
    if np.min(vm) < 0 or u[:, 0].mean() <= 0:
        raise ValueError("Unphysical reference values")
    return {"u": u.T[None], "vm": vm[None, None]}


class PlateArm:
    def __init__(self, mode, folder, calls, policy):
        self.spec = problem()
        if mode not in ("fem", "guarded"):
            raise ValueError(mode)
        self.mode, self.policy = mode, policy
        self.calls = learning.SolveBudget(calls)
        self.remaining = {MEDIUM: calls, FINE: calls}
        if mode == "guarded":
            self.model, self.calibration = load_selected(folder)

    def evaluate(self, radius, spacing):
        from plate_compare import plate_regions

        q = query(radius, spacing)
        evidence = {
            "geometry_m": [radius, spacing],
            "request_id": self.spec.request_id(q),
            "calls": [],
        }

        def solve_at(q, h):
            if self.remaining[h] <= 0:
                raise PermissionError("Mesh allowance exhausted")
            self.remaining[h] -= 1
            call = {"h_m": h, "peak_Pa": None}
            evidence["calls"].append(call)
            start = perf_counter()
            try:
                y = primary(q, h)
                call["peak_Pa"] = float(y["vm"].max())
                return y
            finally:
                call["seconds"] = perf_counter() - start

        def review(q, y):
            peak = float(y["vm"].max())
            side = "above" if peak >= THRESHOLD else "below"
            if abs(peak - THRESHOLD) <= 0.05 * THRESHOLD:
                finer = solve_at(q, FINE)
                side = classify(peak, float(finer["vm"].max()), THRESHOLD)
            evidence["resolution"] = side
            return side in {"above", "below"}

        def screen(q, y):
            low, high = learning.calibrated_peak_interval(
                y["vm"],
                field="vm",
                calibration=self.calibration,
                model_id=self.model.model_id,
                expected_calibration=self.calibration["calibration_id"],
                regions=plate_regions(positions(q)),
            )[0]
            evidence["predicted_Pa"] = float(y["vm"].max())
            evidence["interval_Pa"] = [low, high]
            return (
                y["vm"].min() >= 0
                and y["u"][0, 0].mean() > 0
                and (high < THRESHOLD or low >= THRESHOLD)
            )

        def reference(q):
            return solve_at(q, MEDIUM)

        def valid(q):
            return bool(0.15 <= q["radius"][0] <= 0.35 and 1 <= q["spacing"][0] <= 1.6)

        def save(y):
            evidence["fields"] = {k: v[0].tolist() for k, v in y.items()}
            evidence["probes_m"] = q["probes"][0].tolist()

        ref = self.spec.bind(reference, revision="plate:h0.0175:v1", signature=self.spec)
        if self.mode == "fem":
            y = ref(q)
            evidence["status"] = "reference" if review(q, y) else "deferred"
            if evidence["status"] == "reference":
                save(y)
        else:
            decision = learning.route_fields(
                q,
                model=self.model,
                policy_id=self.policy,
                domain=valid,
                check=screen,
                reference=ref,
                reference_check=review,
                budget=self.calls,
            )
            evidence["decision"] = decision.summary()
            evidence["status"] = decision.status
            if decision.prediction is not None:
                outputs = decision.prediction.outputs
                save(outputs)
                if decision.status == "direct":
                    evidence["resolution"] = (
                        "above" if outputs["vm"].max() >= THRESHOLD else "below"
                    )
        return evidence


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("block")
    parser.add_argument("mode", choices=("fem", "guarded"))
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--authorize", type=int, required=True, help="Maximum FEM calls at both levels combined"
    )
    args = parser.parse_args()
    spec = json.loads(args.plan.read_bytes())
    policy = spec.pop("id")
    if policy != provenance.content_fingerprint(spec):
        raise ValueError("Unrecognized experiment")
    draws = spec["blocks"][args.block]
    if (
        args.mode == "guarded"
        and hashlib.sha256((args.data / "calibration.json").read_bytes()).hexdigest()
        != spec["calibration_sha256"]
    ):
        raise ValueError("Changed calibration")
    if args.authorize != 2 * len(draws):
        raise PermissionError("Expected the exact preregistered call allowance")
    for file, digest in spec["sources"].items():
        if hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed: {file}")
    import agentfem

    import agentfem_learning

    for package in (agentfem, agentfem_learning):
        if not Path(package.__file__).resolve().is_relative_to(Path(sys.prefix)):
            raise RuntimeError("Run this gate with the installed pair")

    started = perf_counter()
    with args.out.open("x", encoding="utf-8") as stream:

        def publish(obj):
            print(
                json.dumps(obj, allow_nan=False, separators=(",", ":")), file=stream, flush=True
            )

        arm = PlateArm(args.mode, args.data, len(draws), policy)
        if args.mode == "guarded" and arm.model.model_id != spec["model_id"]:
            raise ValueError("Model changed")
        publish(
            {
                "arm": args.mode,
                "policy": policy,
                "block": args.block,
                "initialization": perf_counter() - started,
                "model_id": arm.model.model_id if args.mode == "guarded" else None,
            }
        )
        for point in draws:
            t = perf_counter()
            result = arm.evaluate(*point)
            result["seconds"] = perf_counter() - t
            publish(result)
            if result["status"] == "failed":
                raise RuntimeError("Aborted on solver or model failure; keep partial output")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        publish(
            {
                "service_seconds": perf_counter() - started,
                "cpu_seconds": process_time(),
                "peak_rss": rss,
                "rss_unit": "bytes" if platform.system() == "Darwin" else "KiB",
                "remaining": arm.remaining,
            }
        )


if __name__ == "__main__":
    run()
