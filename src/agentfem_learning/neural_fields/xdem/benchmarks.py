"""Published stress-intensity references and fail-closed comparisons."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite, pi, sqrt

from agentfem import fracture

from .finite_domain import (
    point_displacement,
    rectangular_domain,
    spatial_displacement_bc,
    static_crack_problem,
    traction_bc,
    westergaard_center_crack_displacement_field,
    williams_displacement_field,
)


def sif_ordering(rows):
    """Check separation of adjacent distinct reference levels within each mode.

    Equal reference values form one group. No ordering is imposed within a
    group, and gap ratios describe contrast, not absolute SIF accuracy.
    """
    comparisons = []
    for mode in ("k_i", "k_ii"):
        levels = {}
        for row in rows:
            levels.setdefault(row["expected_" + mode], []).append(row["actual_" + mode])
        ordered = sorted(levels)
        for low, high in pairwise(ordered):
            gap = min(levels[high]) - max(levels[low])
            comparisons.append({
                "mode": mode,
                "expected_gap": high - low,
                "minimum_actual_gap": gap,
                "gap_ratio": gap / (high - low),
            })
    return {
        "preserved": all(row["minimum_actual_gap"] > 0 for row in comparisons),
        "minimum_gap_ratio": min((row["gap_ratio"] for row in comparisons), default=None),
        "comparisons": comparisons,
    }


@dataclass(frozen=True)
class PublishedSIFReference2D:
    """Immutable published values for one stationary LEFM benchmark.

    Values are dimensionless unless ``normalization`` declares otherwise.
    The reference is deliberately separate from a solver result: registering a
    paper does not make a provider verified until ``compare`` accepts every
    declared crack tip.
    """

    key: str
    citation: str
    url: str
    expected: Mapping[str, tuple[float, float]]
    normalization: str
    geometry: Mapping[str, object]
    relative_tolerance: float = 0.05
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = {
            str(tip_id): (float(pair[0]), float(pair[1]))
            for tip_id, pair in self.expected.items()
        }
        if not values or any(
            not isfinite(component)
            for pair in values.values()
            for component in pair
        ):
            raise ValueError("PublishedSIFReference2D requires finite tip values.")
        tolerance = float(self.relative_tolerance)
        if not 0.0 < tolerance < 1.0:
            raise ValueError("relative_tolerance must lie in (0, 1).")
        object.__setattr__(self, "expected", values)
        object.__setattr__(self, "geometry", dict(self.geometry))
        object.__setattr__(self, "relative_tolerance", tolerance)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def compare(self, reports, *, scale: float = 1.0) -> dict[str, object]:
        """Compare every named tip without averaging away a failed tip."""

        selected_scale = float(scale)
        if not isfinite(selected_scale) or selected_scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        identifiers = tuple(item.tip_id for item in reports.reports)
        if len(identifiers) != len(self.expected) or set(identifiers) != set(self.expected):
            raise ValueError("Benchmark and reported active tips must match exactly.")
        rows = []
        for tip_id, expected in self.expected.items():
            report = reports.report(tip_id)
            actual = (float(report.k_i) / selected_scale, float(report.k_ii) / selected_scale)
            if not all(isfinite(v) for v in (*actual, report.path_variation)) or report.path_variation < 0:
                raise ValueError(f"Invalid SIF or path variation for {tip_id}.")
            errors = tuple(
                abs(value - target) / max(abs(target), 1.0)
                for value, target in zip(actual, expected, strict=True)
            )
            rows.append(
                {
                    "tip_id": tip_id,
                    "expected_k_i": expected[0],
                    "expected_k_ii": expected[1],
                    "actual_k_i": actual[0],
                    "actual_k_ii": actual[1],
                    "relative_errors": errors,
                    "path_variation": float(report.path_variation),
                    "accepted": max(errors) <= self.relative_tolerance
                    and report.status == "accepted",
                }
            )
        ordering = sif_ordering(rows)
        return {
            "kind": "published_sif_comparison_2d",
            "reference": self.summary(),
            "status": "accepted"
            if all(row["accepted"] for row in rows) and ordering["preserved"]
            else "failed",
            "ordering": ordering,
            "tips": rows,
        }

    def summary(self) -> dict[str, object]:
        return {
            "kind": "published_sif_reference_2d",
            "key": self.key,
            "citation": self.citation,
            "url": self.url,
            "expected": dict(self.expected),
            "normalization": self.normalization,
            "geometry": dict(self.geometry),
            "relative_tolerance": self.relative_tolerance,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_summary(cls, summary: Mapping[str, object]):
        """Restore a reference embedded in a serializable scientific problem."""

        payload = dict(summary)
        expected = {
            name: tuple(values)
            for name, values in dict(payload["expected"]).items()
        }
        return cls(
            key=payload["key"],
            citation=payload["citation"],
            url=payload["url"],
            expected=expected,
            normalization=payload["normalization"],
            geometry=payload["geometry"],
            relative_tolerance=payload["relative_tolerance"],
            metadata=payload.get("metadata", {}),
        )


def xvem_mixed_mode_reference() -> PublishedSIFReference2D:
    """Published finite square mixed-mode patch with ``K_I=K_II=1``.

    Benvenuti et al. impose the exact near-tip field on the square boundary.
    The current internal-crack finite-domain provider uses this as the public
    single-tip promotion target; boundary-terminating geometry remains a
    separate capability gate rather than being silently approximated.
    """

    return PublishedSIFReference2D(
        key="benvenuti_chiozzi_manzini_sukumar_2022_mixed_mode",
        citation=(
            "E. Benvenuti, A. Chiozzi, G. Manzini and N. Sukumar, "
            "Extended virtual element method for two-dimensional linear "
            "elastic fracture, 2022, arXiv:2111.04150."
        ),
        url="https://arxiv.org/abs/2111.04150",
        expected={"main:end": (1.0, 1.0)},
        normalization="reported K_I and K_II",
        geometry={
            "domain": (-1.0, 1.0, -1.0, 1.0),
            "crack": ((-1.0, 0.0), (0.0, 0.0)),
            "assumption": "plane_strain",
            "young_modulus": 1.0e5,
            "poisson_ratio": 0.3,
        },
        relative_tolerance=0.05,
        metadata={"paper_section": "5.3", "promotion_role": "single_crack"},
    )


def xvem_mixed_mode_domain_problem(material=None):
    """Create the public boundary-terminating mixed-mode X-VEM problem.

    The left crack mouth is a stable, inactive boundary endpoint.  Only the
    interior endpoint is enriched and reported.  Exact mixed-mode displacement
    data are imposed on the four outer edges through the spatial hard-boundary
    contract; their interior extension is constructed by the provider and is
    not taken from the benchmark solution.
    """

    selected_material = material or fracture.linear_elastic_fracture_material(
        young_modulus=1.0e5,
        poisson_ratio=0.3,
        assumption="plane_strain",
    )
    reference = xvem_mixed_mode_reference()
    boundary_field = williams_displacement_field(
        "mixed_mode_exact_boundary",
        tip=(0.0, 0.0),
        crack_angle=0.0,
        k_i=1.0,
        k_ii=1.0,
        metadata={
            "role": "published_boundary_data",
            "reference": reference.key,
            "interior_extension": "declared_field",
            "evidence_role": "extended_patch_test",
        },
    )
    return static_crack_problem(
        domain=rectangular_domain((-1.0, 1.0, -1.0, 1.0), name="square"),
        material=selected_material,
        cracks=fracture.crack_set(
            fracture.segment(
                "main",
                start=(-1.0, 0.0),
                end=(0.0, 0.0),
                metadata={
                    "active_ends": ("end",),
                    "start_role": "boundary_crack_mouth",
                },
            )
        ),
        conditions=(
            spatial_displacement_bc(
                "exact_outer_displacement",
                ("left", "right", "bottom", "top"),
                boundary_field,
            ),
        ),
        name="xvem_mixed_mode_finite_domain",
        metadata={
            "reference": reference.summary(),
            "reference_scale": 1.0,
            "benchmark_role": "public_single_active_tip_gate",
            "validation_class": "extended_patch_test",
        },
    )


def griffith_center_crack_reference() -> PublishedSIFReference2D:
    """Classical infinite-body Mode-I limit for a centered straight crack."""

    return PublishedSIFReference2D(
        key="griffith_center_crack_remote_tension",
        citation=(
            "A. A. Griffith, The phenomena of rupture and flow in solids, "
            "Philosophical Transactions of the Royal Society A, 1921."
        ),
        url="https://doi.org/10.1098/rsta.1921.0006",
        expected={"main:start": (1.0, 0.0), "main:end": (1.0, 0.0)},
        normalization="K_I / (sigma * sqrt(pi * a)); K_II identically zero",
        geometry={"kind": "center_crack_in_infinite_elastic_solid"},
        relative_tolerance=0.05,
        metadata={"promotion_role": "single_crack_domain_limit"},
    )


def center_crack_domain_problem(
    material,
    *,
    half_crack_length: float = 1.0,
    half_width: float = 12.0,
    half_height: float = 12.0,
    remote_stress: float = 1.0,
):
    """Create a traction-driven finite truncation of Griffith's crack.

    Two point gauges remove only rigid translation and rotation. Domain-size
    convergence remains mandatory before comparison to the infinite-body
    reference.
    """

    a = float(half_crack_length)
    width = float(half_width)
    height = float(half_height)
    stress = float(remote_stress)
    if min(a, width, height, stress) <= 0.0 or a >= width:
        raise ValueError(
            "Require positive geometry/stress and half_crack_length < half_width."
        )
    return static_crack_problem(
        domain=rectangular_domain((-width, width, -height, height), name="plate"),
        material=material,
        cracks=fracture.crack_set(
            fracture.segment("main", start=(-a, 0.0), end=(a, 0.0))
        ),
        conditions=(
            traction_bc("remote_top", "top", (0.0, stress)),
            traction_bc("remote_bottom", "bottom", (0.0, -stress)),
            point_displacement("origin_gauge", (-width, -height), (0.0, 0.0)),
            point_displacement("rotation_gauge", (width, -height), (None, 0.0)),
        ),
        name="griffith_center_crack_domain_limit",
        metadata={
            "reference": griffith_center_crack_reference().summary(),
            "reference_scale": stress * sqrt(pi * a),
            "neural_representation": "riemann_sheet_coordinate",
            "representation_reference": (
                "analytic two-sheet square-root coordinate for a finite crack"
            ),
        },
    )


def center_crack_exact_solution_problem(
    material,
    *,
    half_crack_length: float = 1.0,
    half_width: float = 12.0,
    half_height: float = 12.0,
    remote_stress: float = 1.0,
):
    """Two-tip extended patch test using the exact Westergaard solution.

    Unlike :func:`center_crack_domain_problem`, this verifies formula
    implementation, two-sheet kinematics, and both SIF extractors. The exact
    field is intentionally supplied throughout the domain and the neural
    correction must vanish; it is not reported as a predictive solve.
    """

    a = float(half_crack_length)
    width = float(half_width)
    height = float(half_height)
    stress = float(remote_stress)
    if min(a, width, height, stress) <= 0.0 or a >= width:
        raise ValueError(
            "Require positive geometry/stress and half_crack_length < half_width."
        )
    reference = griffith_center_crack_reference()
    boundary_field = westergaard_center_crack_displacement_field(
        "exact_westergaard_outer_displacement",
        half_crack_length=a,
        remote_stress=stress,
        metadata={
            "role": "published_boundary_data",
            "reference": reference.key,
            "source": "https://doi.org/10.1007/s10704-019-00351-3",
            "interior_extension": "declared_field",
        },
    )
    return static_crack_problem(
        domain=rectangular_domain((-width, width, -height, height), name="plate"),
        material=material,
        cracks=fracture.crack_set(
            fracture.segment("main", start=(-a, 0.0), end=(a, 0.0))
        ),
        conditions=(
            spatial_displacement_bc(
                "exact_westergaard_outer_displacement",
                ("left", "right", "bottom", "top"),
                boundary_field,
            ),
        ),
        name="griffith_center_crack_exact_solution",
        metadata={
            "reference": reference.summary(),
            "reference_scale": stress * sqrt(pi * a),
            "neural_representation": "riemann_sheet_coordinate",
            "representation_reference": (
                "analytic two-sheet square-root coordinate for a finite crack"
            ),
            "benchmark_role": "public_center_crack_two_tip_extended_patch_test",
            "validation_class": "extended_patch_test",
        },
    )


def two_collinear_cracks_reference(a_over_l: float = 0.5) -> PublishedSIFReference2D:
    """Equal collinear-crack values from Denda (1999), Table 3, Ref. 27.

    The table reports an infinite elastic solid under remote tension with two
    equal cracks of half-length ``a`` and half center spacing ``L``.  At
    ``a/L=0.5`` the normalized outer (B) and inner (A) factors are 1.02795
    and 1.04796, respectively. The tip mapping is part of the reference ID.
    """

    ratio = float(a_over_l)
    if not isfinite(ratio) or abs(ratio - 0.5) > 1.0e-12:
        raise ValueError("The bundled published table currently fixes a/L=0.5.")
    return PublishedSIFReference2D(
        key="denda_1999_table3_ref27_two_collinear_a_over_l_0_5",
        citation=(
            "M. Denda, Journal of the Chinese Institute of Engineers 22(6), "
            "677-693 (1999), Fig. 2 and Table 3, isotropic reference column [27]."
        ),
        url="https://msvlab.ntou.edu.tw/journal/22-6/EJ061199900677.pdf#page=11",
        expected={
            "left:start": (1.02795, 0.0),
            "left:end": (1.04796, 0.0),
            "right:start": (1.04796, 0.0),
            "right:end": (1.02795, 0.0),
        },
        normalization="K_I / (sigma * sqrt(pi * a)); K_II identically zero",
        geometry={
            "kind": "two_equal_collinear_cracks_in_infinite_elastic_solid",
            "a_over_L": ratio,
            "loading": "uniform_remote_mode_i_tension",
        },
        relative_tolerance=0.05,
        metadata={"published_table": "Table 3, [27]", "promotion_role": "two_crack",
                  "inner": "A", "outer": "B"},
    )


def collinear_pair_reference(
    left_half_length: float, right_half_length: float, half_center_spacing: float
) -> PublishedSIFReference2D:
    """Evaluate the infinite-plane opening reference for two separated slits.

    Use a common scale based on the shorter half-length. Solve the two
    single-valued displacement conditions by Gauss-Chebyshev quadrature.
    No reference coefficients enter the displacement approximation.
    """
    import numpy as np

    left, right, spacing = map(float, (left_half_length, right_half_length, half_center_spacing))
    if not all(isfinite(x) and x > 0 for x in (left, right, spacing)):
        raise ValueError("Expected positive finite half lengths and spacing.")
    l_ratio, r_ratio = left / spacing, right / spacing
    if l_ratio + r_ratio >= 2 or min(l_ratio, r_ratio) < 1e-6:
        raise ValueError("Expected separated, numerically resolved slits.")
    endpoints = np.array([-1 - l_ratio, -1 + l_ratio, 1 - r_ratio, 1 + r_ratio])

    def factors(count):
        nodes = np.cos(pi * (np.arange(count) + 0.5) / count)
        moments = []
        for offset, radius, other in ((-1, l_ratio, endpoints[2:]), (1, r_ratio, endpoints[:2])):
            x = offset + radius * nodes
            weight = 1 / np.sqrt((x - other[0]) * (x - other[1]))
            moments.append([np.mean(weight * x**power) for power in range(3)])
        matrix = np.asarray(moments)
        constant, linear = np.linalg.solve(matrix[:, :2], -matrix[:, 2])
        if abs(linear + endpoints.sum() / 2) > 1e-10:
            raise ValueError("Unresolved crack closure conditions.")
        numerator = abs(endpoints**2 + linear * endpoints + constant)
        differences = endpoints[:, None] - endpoints[None, :]
        np.fill_diagonal(differences, 1)
        return numerator * np.sqrt(2 / (min(l_ratio, r_ratio) * abs(differences.prod(axis=1))))

    coarse, fine = factors(128), factors(256)
    if not np.isfinite(fine).all() or not np.allclose(coarse, fine, rtol=1e-10, atol=0):
        raise ValueError("Unresolved crack closure quadrature.")
    if left == right:
        fine = (fine + fine[::-1]) / 2
    names = ("left:start", "left:end", "right:start", "right:end")
    return PublishedSIFReference2D(
        key=f"collinear_pair_mode_i:{l_ratio.hex()}:{r_ratio.hex()}",
        citation="Journal of Mechanics (2021), doi:10.1093/jom/ufab023, Eqs. 25, 27 and 29; pure opening limit.",
        url="https://doi.org/10.1093/jom/ufab023",
        expected={name: (float(v), 0.0) for name, v in zip(names, fine, strict=True)},
        normalization="K_I / (sigma * sqrt(pi * min(a_left, a_right))); K_II zero",
        geometry={"left_a_over_L": l_ratio, "right_a_over_L": r_ratio,
                  "loading": "uniform_remote_mode_i_tension"},
        metadata={"promotion_role": "two_crack", "reference_method": "closure_moments"},
    )


def two_collinear_cracks_domain_problem(
    material,
    *,
    half_crack_length: float = 1.0,
    half_center_spacing: float = 2.0,
    right_half_crack_length: float | None = None,
    half_width: float = 20.0,
    half_height: float = 20.0,
    remote_stress: float = 1.0,
):
    """Create a finite truncation for four-tip interaction evidence."""

    a = float(half_crack_length)
    spacing = float(half_center_spacing)
    width = float(half_width)
    height = float(half_height)
    stress = float(remote_stress)
    right = a if right_half_crack_length is None else float(right_half_crack_length)
    if not all(isfinite(x) and x > 0 for x in (a, right, spacing, width, height, stress)):
        raise ValueError("Two-crack benchmark controls must be positive.")
    if 2 * spacing <= a + right or spacing + max(a, right) >= width:
        raise ValueError("Cracks must be separated and strictly inside the domain.")
    reference = (
        two_collinear_cracks_reference(a / spacing)
        if a == right and abs(a / spacing - 0.5) <= 1e-12
        else collinear_pair_reference(a, right, spacing)
    )
    return static_crack_problem(
        domain=rectangular_domain((-width, width, -height, height), name="plate"),
        material=material,
        cracks=fracture.crack_set(
            fracture.segment(
                "left", start=(-spacing - a, 0.0), end=(-spacing + a, 0.0)
            ),
            fracture.segment(
                "right", start=(spacing - right, 0.0), end=(spacing + right, 0.0)
            ),
        ),
        conditions=(
            traction_bc("remote_top", "top", (0.0, stress)),
            traction_bc("remote_bottom", "bottom", (0.0, -stress)),
            point_displacement("origin_gauge", (-width, -height), (0.0, 0.0)),
            point_displacement("rotation_gauge", (width, -height), (None, 0.0)),
        ),
        name="two_collinear_cracks_domain_limit",
        metadata={
            "reference": reference.summary(),
            "reference_scale": stress * sqrt(pi * min(a, right)),
        },
    )


__all__ = [
    "PublishedSIFReference2D",
    "center_crack_domain_problem",
    "center_crack_exact_solution_problem",
    "collinear_pair_reference",
    "griffith_center_crack_reference",
    "two_collinear_cracks_domain_problem",
    "two_collinear_cracks_reference",
    "xvem_mixed_mode_domain_problem",
    "xvem_mixed_mode_reference",
]
