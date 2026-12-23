"""Independent static boundary resultants for planar traction problems."""

from math import isfinite

import numpy as np

from .finite_domain import PointDisplacementCondition2D, VectorBoundaryCondition2D


def traction_balance(problem, field, *, order=32):
    """Integrate σ·n at Gauss points on the rectangle, per unit thickness.

    A field only needs stress(points) -> (n,2,2) in global coordinates.
    Requires prescribed and free tractions, three rigid-motion gauges, no
    body forces and traction-free internal cuts. The moment is about the
    rectangle centre, positive counterclockwise. No pass threshold is implied.
    """
    if type(order) is not int or not 2 <= order <= 100:
        raise ValueError("Expected an integer Gauss order from 2 through 100.")
    targets = {}
    gauges = 0
    for bc in problem.conditions:
        if isinstance(bc, PointDisplacementCondition2D):
            gauges += sum(v is not None for v in bc.value)
        elif isinstance(bc, VectorBoundaryCondition2D) and bc.kind == "traction":
            if bc.boundary in targets:
                raise ValueError("More than one traction on the same side.")
            targets[bc.boundary] = np.asarray(bc.value, float)
        else:
            raise ValueError("Traction balance excludes unknown displacement reactions.")
    if gauges != 3:
        raise ValueError("Expected only three rigid-motion gauges.")
    xmin, xmax, ymin, ymax = problem.domain.bounds
    mid = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    width, height = xmax - xmin, ymax - ymin
    rules = {
        "left": ((-1, 0), height),
        "right": ((1, 0), height),
        "bottom": ((0, -1), width),
        "top": ((0, 1), width),
    }
    scale = max((np.linalg.norm(t) for t in targets.values()), default=0.0)
    force_scale = max(
        (np.linalg.norm(t) * rules[name][1] for name, t in targets.items()), default=0.0
    )
    if not isfinite(force_scale) or force_scale <= 0:
        raise ValueError("A nonzero finite traction is required.")
    moment_scale = force_scale * max(width, height)
    x, w = np.polynomial.legendre.leggauss(order)
    edges = {}
    force = np.zeros(2)
    moment = 0.0
    prescribed_force = np.zeros(2)
    prescribed_moment = 0.0
    for name, (normal, length) in rules.items():
        arm = np.tile(np.array(normal) * [width / 2, height / 2], (order, 1))
        tangent_axis = 1 if normal[0] else 0
        arm[:, tangent_axis] = x * length / 2
        values = np.asarray(field.stress(mid + arm))
        if (
            values.dtype.kind not in "fiu"
            or values.shape != (order, 2, 2)
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid Cauchy stress samples on {name}.")
        stress = values.astype(float)
        traction = stress @ np.array(normal)
        target = targets.get(name, np.zeros(2))
        weights = w * length / 2
        integral = weights @ traction
        torque = float(weights @ (arm[:, 0] * traction[:, 1] - arm[:, 1] * traction[:, 0]))
        relative_rms = float(
            np.sqrt(w @ np.sum(((traction - target) / scale) ** 2, axis=1) / 2)
        )
        force += integral
        moment += torque
        prescribed_force += length * target
        prescribed_moment += float(weights @ (arm[:, 0] * target[1] - arm[:, 1] * target[0]))
        edges[name] = {
            "force": integral.tolist(),
            "moment": torque,
            "relative_rms": relative_rms,
            "target": target.tolist(),
        }
    errors = {
        "relative_net_force": float(np.linalg.norm(force) / force_scale),
        "relative_net_moment": float(abs(moment) / moment_scale),
        "relative_prescribed_force": float(np.linalg.norm(prescribed_force) / force_scale),
        "relative_prescribed_moment": float(abs(prescribed_moment) / moment_scale),
        "worst_relative_rms": max(e["relative_rms"] for e in edges.values()),
    }
    if not all(isfinite(error) for error in errors.values()):
        raise ValueError("Non-finite traction balance.")
    return {
        "order": order,
        "origin": mid.tolist(),
        "edges": edges,
        "net_force": force.tolist(),
        "net_moment": moment,
        "force_scale": float(force_scale),
        "moment_scale": float(moment_scale),
        **errors,
    }
