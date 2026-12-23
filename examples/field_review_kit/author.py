# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Run locally on the model owner's machine. Only the answers leave this process."""

import argparse

import numpy as np
from problem import PROBLEM, X, challenge, new_directory


def predict(request):
    a = request["a"][:, None]
    z = a * X
    return {"rise": 10 * X * (1 - z / 2 + z**2 / 3)}


def constant(request):
    return {"rise": np.tile(10 * X, (len(request["a"]), 1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--negative", action="store_true", help="Submit a constant-k baseline")
    args = parser.parse_args()
    # Replace this callable and revision. Check your model's own physical
    # declaration, then translate its arrays to the problem convention.
    model = PROBLEM.bind(
        constant if args.negative else predict,
        signature=PROBLEM,
        revision="constant-k-v1" if args.negative else "series-2-v1",
    )
    answers = model.submit(challenge())
    answers.write(new_directory(args.directory))
    print(answers.fingerprint)


if __name__ == "__main__":
    main()
