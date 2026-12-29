"""Equal-budget acquisition diagnostic. Never open calibration or confirmation labels."""

import json

from active import design, reference, request
from agentfem import campaigns, learning


def compare():
    rows = []
    for start in (
        (200, 1200, 2200, 3200, 4200),
        (200, 600, 1600, 3100, 4200),
        (200, 1300, 2800, 3800, 4200),
    ):
        campaign, initial, study = design(start)
        training = study.adapter.assemble(campaign.run(initial))
        fitted = study.fit(training)
        validation = study.cases(study.validation)
        truth = reference(validation)["rise"]
        inputs = request(validation)
        fixed = (700, 1700, 2700, 3700)
        # Train the fixed control afresh, also on nine distinct FE solutions.
        control = campaigns.explicit(
            campaign.parameter_space, ({"a": i / 10000} for i in (*start, *fixed))
        )
        control = study.fit(study.adapter.assemble(campaign.run(campaign.plan(control))))
        contenders = {"fixed": control}
        for name in ("coverage", "disagreement"):
            plan = fitted.propose(
                budget=4, maximum_candidates=4, disagreement=name == "disagreement"
            )
            contenders[name] = fitted.refine(campaign, plan, expected_plan=plan.fingerprint)
        for name, candidate in contenders.items():
            if candidate.training.case_count != 9:
                raise ValueError("Inconsistent sampling budget.")
            rows.append(
                {
                    "initial": [i / 10000 for i in start],
                    "sampling": name,
                    "training": sorted(candidate.training.parameters["a"].tolist()),
                    "validation_worst_l2": {
                        key: learning.sampled_field_errors(truth, model(inputs)["rise"])["all"][
                            "worst_l2"
                        ]
                        for key, model in candidate.models.items()
                    },
                }
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
