"""Frozen synthetic cyclic checks. No material implementation or FE backend."""

import numpy as np

MANIFEST = "96f42b5d37e159f85b2f45c67f401872c32310caeed93e7d4ed0136ff0563272"
WEIGHTS = "2ed35af21f3c11d6f2237485871ac39d63b084eeb47b6c341175ab6ccb0f960a"
PARAMETERS = {"young": 190e9, "poisson": 0.30, "yield_stress": 280e6}
HARDENING = 1.4e9
POLICY = "unit-cube-reversal-v1"
DOMAIN = "Homogeneous unit cube; x-strain, zero transverse traction; 12 stations"
LAWS = ("j2", "learned")


def stations():
    return np.interp(np.arange(13), [0, 4, 8, 12], [0, 0.0032, -0.0024, 0.0016])


def cyclic(density):
    phase = np.arange(64 * density + 1) % (4 * density)
    return 0.00175 * np.interp(phase, np.arange(5) * density, [0, 1, 0, -1, 0])


def scalar_return(strain):
    """Uniaxial reduction, independent of both tensor update routines."""
    young = PARAMETERS["young"]
    plastic = cumulative = 0.0
    stress = []
    for total in strain:
        trial = (total - plastic) * young
        excess = abs(trial) - PARAMETERS["yield_stress"] - cumulative * HARDENING
        increment = max(0.0, excess) / (young + HARDENING)
        plastic += np.copysign(increment, trial)
        cumulative += increment
        stress.append((total - plastic) * young)
    return np.array(stress)


def vector(values, count):
    data = np.asarray(values)
    if data.shape != (count,) or data.dtype.kind not in "iuf" or not np.all(np.isfinite(data)):
        raise ValueError("Missing, non-real or non-finite station evidence.")
    return data.astype(float)


def check_path(row, strain):
    n = len(strain)
    if not np.array_equal(vector(row["strain"], n), strain):
        raise ValueError("Changed strain path.")
    peeq = vector(row["peeq"], n)
    lateral = vector(row["maximum_free_stress_pa"], n)
    if not (
        row["in_domain"] is True
        and peeq[0] == 0
        and 0 < peeq[-1] <= 0.03
        and np.min(np.diff(peeq)) >= -1e-12
        and np.min(lateral) >= 0
        and np.max(lateral) <= 10.0
    ):
        raise ValueError("Incomplete, out-of-domain or uncontrolled material response.")
    stress = vector(row["stress_pa"], n)
    if stress[0] != 0.0:
        raise ValueError("This protocol starts stress-free.")
    return stress


def checks(trace):
    """Rebuild comparisons from observations, not from acceptance labels."""
    from agentfem import verification

    claims = []

    def compare(name, actual, expected, atol, reference, rtol=0.0):
        claims.append(
            verification.VerificationClaim.compare(
                name=name,
                observable=name,
                actual=actual,
                expected=expected,
                absolute_tolerance=atol,
                relative_tolerance=rtol,
                reference=reference,
                validity_domain=DOMAIN,
            )
        )

    if (
        trace["policy"] != POLICY
        or trace["parameters"] != PARAMETERS
        or trace["hardening_pa"] != HARDENING
    ):
        raise ValueError("Unexpected protocol.")
    strain = stations()
    exact = scalar_return(strain)
    for law in LAWS:
        point = check_path(trace["points"][law], strain)
        if law == "j2":
            compare("j2_point_pa", point, exact, 10.0, "scalar return")
        row = trace["structure"][law]
        force = vector(row["right_n"], 12)
        opposite = vector(row["left_n"], 12)
        compare(
            law + "_hooke_pa",
            [point[1], force[0]],
            strain[1] * PARAMETERS["young"],
            10.0,
            "Hooke",
        )
        compare(
            law + "_force_n",
            force,
            (exact if law == "j2" else point)[1:],
            100.0,
            "scalar return x area" if law == "j2" else "mixed stress x area",
        )
        compare(law + "_balance_n", force + opposite, 0.0, 100.0, "opposing supports")
        compare(
            law + "_resumed_n",
            vector(row["resumed_n"], 8),
            force[4:],
            1e-4,
            "uninterrupted after station 4",
            1e-10,
        )
        errors = row["state_scaled_max"]
        if not {"displacement", "plastic_strain"}.issubset(errors) or not {
            "equivalent_plastic_strain" if law == "j2" else "peeq"
        }.issubset(errors):
            raise ValueError("Missing state evidence.")
        scaled = vector([errors[key] for key in sorted(errors)], len(errors))
        if np.min(scaled) < 0:
            raise ValueError("Expected non-negative differences.")
        compare(
            law + "_resumed_state",
            scaled,
            0.0,
            1.0,
            "absolute error / (1e-12 + 1e-10 |uninterrupted|)",
        )
    tangent = vector(trace["tangent_relative_error"], 3)
    if np.min(tangent) < 0 or trace["ood"] != "AFM-MATERIAL-OUT-OF-DOMAIN":
        raise ValueError("Missing tangent or refusal.")
    compare(
        "discrete_tangent",
        tangent,
        0.0,
        2.0e-5,
        "fixed old state; central h=1e-8 at stations 1,4,8",
    )
    return verification.report(*claims, scope=DOMAIN)


def cycle_comparisons(paths):
    """Recompute starting at the recorded stations, without loading either material."""
    if set(paths) != {f"{name}_{d}" for name in LAWS for d in (3, 6)}:
        raise ValueError("Incomplete set of cycles.")
    raw, loop, summary = {}, {}, {}
    for density in (3, 6):
        x = cyclic(density)
        for name in LAWS:
            key = f"{name}_{density}"
            row = paths[key]
            stress = check_path(row, x)
            if name == "j2" and np.max(np.abs(scalar_return(x) - stress)) > 10:
                raise ValueError("J2 history disagrees with the scalar control.")
            raw[key] = stress
            stride = 4 * density
            starts = np.arange(0, len(x), stride)
            integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
            work = np.asarray(
                [
                    integrate(stress[i : i + stride + 1], x[i : i + stride + 1])
                    for i in starts[:-1]
                ]
            )
            closing = stress[stride::stride]
            loop[key] = work
            report = row["cycles"]
            if (
                not all(type(i) is int for i in report["boundaries"])
                or report["boundaries"] != starts.tolist()
            ):
                raise ValueError("Cycle phases changed.")
            for field, expected in {
                "signed_work_j_per_m3": work,
                "closing_stress_pa": closing,
                "strain_range": np.full(16, 0.00350),
                "drift_from_first_closure_pa": closing - closing[0],
                "total_signed_work_j_per_m3": np.sum(work),
                "maximum_absolute_stress_pa": np.max(np.abs(stress)),
            }.items():
                values = np.atleast_1d(expected)
                observed = vector(np.atleast_1d(report[field]), len(values))
                if not np.allclose(observed, values, rtol=1.0e-12, atol=1.0e-10):
                    raise ValueError(f"Cycle summary changed: {field}")
    for a, b in (("j2_3", "j2_6"), ("learned_3", "learned_6"), ("j2_6", "learned_6")):
        stride = (len(raw[b]) - 1) // (len(raw[a]) - 1)
        summary[f"{a}_vs_{b}"] = {
            "maximum_common_stress_difference_pa": float(
                np.max(np.abs(raw[a] - raw[b][::stride]))
            ),
            "maximum_loop_work_difference_j_per_m3": float(np.max(np.abs(loop[a] - loop[b]))),
            "total_signed_work_difference_j_per_m3": float(np.sum(loop[a]) - np.sum(loop[b])),
        }
    return summary


def review(record):
    """Project review for admission, including the actual paired reference."""
    metadata = record["metadata"]
    trace = metadata["cyclic_patch"]
    evidence = metadata["learned_constitutive"]
    runtime = evidence["runtime"]
    spec = evidence["specification"]
    names = {item["name"] for item in spec["state_schema"]["variables"]}
    report = checks(trace)
    files = record["artifacts"]
    required = {"reference_checkpoint"} | {
        f"{name}_{key}_state" for name in LAWS for key in ("nodal", "quadrature")
    }
    return (
        required.issubset(files)
        and "learned.checkpoint.json" in files.values()
        and len(set(files.values())) == 6
        and spec["parameters"] == PARAMETERS
        and spec["artifact_sha256"].removeprefix("sha256:") == MANIFEST
        and runtime["weights_sha256"] == WEIGHTS
        and runtime["integration_controls"]
        == {
            "return_mapping": "bracket_secant_implicit_v1",
            "bisection_iterations": 28,
            "direction_iterations": 6,
        }
        and runtime["device"] == "cpu"
        and runtime["dtype"] == "float64"
        and set(trace["structure"]["learned"]["state_scaled_max"]) == names | {"displacement"}
        and evidence["diagnostics"]["accepted_increments"] == 12
        and [s["load_factor"] for s in metadata["solve"]["increments"]]
        == [i / 12 for i in range(1, 13)]
        and report.acceptable
        and record["verification"]["claims"] == report.as_dict()["claims"]
    )
