"""Run the public single- or two-crack XDEM-D promotion candidate."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from agentfem import extensions, fracture, models, studies

from agentfem_learning.neural_fields import xdem


def _pair_sizes(left, right):
    # The science factory uses a common length when right is None. The CLI
    # names each side independently: an omitted side keeps its unit default.
    return {
        "half_crack_length": 1.0 if left is None else left,
        "right_half_crack_length": 1.0 if right is None else right,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", choices=("xvem", "center_exact", "center", "two"), default="xvem"
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lbfgs-steps", type=int, default=12)
    parser.add_argument("--domain-samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quadrature-variant", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--hidden-layers", type=int, nargs="+", default=[48, 48, 48])
    parser.add_argument("--localized-sheet", action="store_true")
    parser.add_argument("--elastic-sheet", action="store_true")
    parser.add_argument("--sheet-order", type=int, choices=range(1, 9))
    parser.add_argument("--mirror-y", action="store_true")
    parser.add_argument("--half-span", type=float)
    parser.add_argument("--right-half-length", type=float)
    parser.add_argument("--left-half-length", type=float)
    parser.add_argument("--half-center-spacing", type=float)
    parser.add_argument("--crack-face-penalty", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/xdem_benchmark"))
    args = parser.parse_args()
    if args.sheet_order is not None and not args.elastic_sheet:
        parser.error("--sheet-order requires --elastic-sheet.")
    if args.case != "two" and any(
        value is not None
        for value in (args.right_half_length, args.left_half_length, args.half_center_spacing)
    ):
        parser.error("Crack half lengths and spacing require --case two.")

    extensions.load_extension("agentfem-learning.xdem")
    material = fracture.linear_elastic_fracture_material(
        young_modulus=1.0e5,
        poisson_ratio=0.3,
        assumption="plane_strain",
    )
    if args.case == "xvem":
        problem = xdem.xvem_mixed_mode_domain_problem(material)
    elif args.case == "center_exact":
        problem = xdem.center_crack_exact_solution_problem(material, remote_stress=1000.0)
    else:
        factory = (
            xdem.center_crack_domain_problem
            if args.case == "center"
            else xdem.two_collinear_cracks_domain_problem
        )
        sizes = (
            {}
            if args.half_span is None
            else {"half_width": args.half_span, "half_height": args.half_span}
        )
        if args.case == "two":
            sizes.update(_pair_sizes(args.left_half_length, args.right_half_length))
            if args.half_center_spacing is not None:
                sizes["half_center_spacing"] = args.half_center_spacing
        problem = factory(material, remote_stress=1000.0, **sizes)
    if args.half_span is not None and args.case not in ("center", "two"):
        parser.error("--half-span requires a traction-driven case.")
    if args.localized_sheet:
        if args.case not in ("center", "two"):
            parser.error("Use the traction-driven center or two-crack candidate.")
        problem = replace(
            problem,
            metadata={
                **problem.metadata,
                "neural_representation": "localized_sheet_gradient",
                "representation_reference": "decaying finite segment branch and distance-weighted derivative",
            },
        )
    if args.elastic_sheet:
        if args.localized_sheet or args.case not in ("center", "two"):
            parser.error("Choose one sheet basis and an internal traction benchmark.")
        problem = replace(problem, metadata={
            **problem.metadata, "neural_representation": "elastic_sheet_potentials",
            **({"sheet_order": args.sheet_order} if args.sheet_order is not None else {}),
            "representation_reference": "analytic finite-segment modes and smooth neural correction",
        })
    if args.mirror_y:
        if args.case not in ("center", "two"):
            parser.error("--mirror-y requires symmetric traction loading.")
        problem = replace(problem, metadata={**problem.metadata, "mirror_y": True})
    specification = xdem.finite_domain_spec(
        problem,
        domain_samples=args.domain_samples,
        quadrature_variant=args.quadrature_variant,
        boundary_samples=256,
    )
    model = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_strain"),
        name=f"xdem_{args.case}_crack_promotion_candidate",
    )
    result = model.step(
        target=specification,
        epochs=args.epochs,
        lbfgs_steps=args.lbfgs_steps,
        seed=args.seed,
        hidden_layers=tuple(args.hidden_layers),
        crack_face_penalty=args.crack_face_penalty,
        progress=True,
        output=args.output / args.case,
    ).solve_result()
    comparison = result.metadata["published_benchmark"]
    print(f"published benchmark: {comparison['status']}")
    for tip in comparison["tips"]:
        print(
            f"  {tip['tip_id']}: K_I={tip['actual_k_i']:.6g}, "
            f"K_II={tip['actual_k_ii']:.6g}, accepted={tip['accepted']}"
        )
    if comparison["status"] != "accepted" or not result.verification.acceptable:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
