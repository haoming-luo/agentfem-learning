"""Project entrypoint. The CLI activates the extension from agentfem.toml."""

from pathlib import Path

from agentfem import models, project, studies

from agentfem_learning.neural_fields.xdem import mode_iii_tip_spec


def main():
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    model = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_strain"),
        name="williams_mode_iii_tip",
    )
    result = model.step(
        target=mode_iii_tip_spec(),
        epochs=500,
        seed=2026,
        device="cpu",
        dtype="float64",
        output=run.artifact("reference"),
    ).solve_result()
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
