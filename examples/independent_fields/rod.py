# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Solve the unmodified field-review kit with an independent 1D FE code."""

import argparse
import runpy
from pathlib import Path

import numpy as np

# Only the public question, not the starter's answer or reviewer.
kit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "field_review_kit/problem.py"))
PROBLEM, X = kit["PROBLEM"], kit["X"]


def solve(slope):
    from skfem import Basis, BilinearForm, ElementLineP1, MeshLine, condense, solve
    from skfem.helpers import dot, grad

    basis = Basis(MeshLine(np.linspace(0, 1, 128)), ElementLineP1())

    @BilinearForm
    def diffusion(u, v, w):
        return 10 * (1 + slope * w.x[0]) * dot(grad(u), grad(v))

    left = basis.get_dofs(lambda x: x[0] == 0).all()
    right = basis.get_dofs(lambda x: x[0] == 1).all()
    load = np.zeros(basis.N)
    load[right] = 100.0
    rise = solve(*condense(diffusion.assemble(basis), load, D=left))
    samples = basis.probes(X[None, :]) @ rise
    if np.min(samples) < -1e-10 or np.min(np.diff(samples)) < -1e-10:
        raise ValueError("Negative or decreasing temperature rise.")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument(
        "--constant", action="store_true", help="omit the conductivity gradient"
    )
    args = parser.parse_args()
    if not hasattr(PROBLEM, "submit_samples"):
        raise SystemExit("feature_missing: use the core with FieldSignature.submit_samples")
    import skfem

    request = kit["challenge"]()
    samples = np.stack([solve(0.0 if args.constant else a) for a in request["a"]])
    law = "constant" if args.constant else "graded"
    answers = PROBLEM.submit_samples(
        request,
        {"rise": samples},
        revision=f"scikit-fem:{skfem.__version__}:rod:{law}:127-p1:v1",
    )
    answers.write(kit["new_directory"](args.output))
    print(answers.fingerprint)


if __name__ == "__main__":
    main()
