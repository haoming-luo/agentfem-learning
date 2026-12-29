# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from agentfem import fields, learning, materials, mesh, models, solvers, steps, studies
from agentfem.constitutive import (
    MaterialParameter,
    MaterialParameterSchema,
    SmallStrainMaterialPointBatchInput,
    SmallStrainMaterialPointInput,
    check_small_strain_material_tangent,
    material_strain_path,
    small_strain_tangent_convention,
)
from agentfem.learning import LearnedConstitutiveSpec
from dolfinx import mesh as dolfinx_mesh
from mpi4py import MPI

from agentfem_learning.learned_constitutive.artifacts import (
    ModelBundleError,
    file_sha256,
    load_model_bundle,
)
from agentfem_learning.learned_constitutive.denim import DENIM, state_schema
from agentfem_learning.learned_constitutive.denim.export import (
    convert_legacy_checkpoint,
    denim_manifest,
)
from agentfem_learning.learned_constitutive.denim.loader import load_denim_v1
from agentfem_learning.learned_constitutive.history import (
    run_small_strain_material_history,
)
from agentfem_learning.learned_constitutive.provider import TorchConstitutiveProvider
from agentfem_learning.learned_constitutive.registry import (
    ArchitectureRegistryError,
    architecture_loader,
    register_architecture,
)

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")


def _bundle(tmp_path, *, channels=2, modify=None, options=None, amend=None):
    root = tmp_path / "bundle"
    root.mkdir(parents=True)
    law = DENIM(channels=channels).double()
    weights = root / "weights.safetensors"
    state = law.state_dict()
    if modify is not None:
        modify(state)
    safetensors.save_file(state, str(weights))
    manifest = denim_manifest(
        weights_sha256=file_sha256(weights),
        channels=channels,
        model_revision="fixed-test-revision",
        dataset_id="tests/material-paths",
        dataset_revision="fixed-dataset-revision",
    )
    if options:
        manifest["architecture"].update(options)
    if amend is not None:
        amend(manifest)
    manifest_path = root / "model.json"
    readme_path = root / "README.md"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    readme_path.write_text("# Test model bundle\n", encoding="utf-8")
    (root / "SHA256SUMS").write_text(
        "".join(
            f"{file_sha256(path)}  {path.name}\n"
            for path in (weights, manifest_path, readme_path)
        ),
        encoding="utf-8",
    )
    return root


def _spec(root, *, channels=2):
    manifest_path = root / "model.json"
    return LearnedConstitutiveSpec(
        provider="agentfem-learning.torch-constitutive",
        architecture="denim.v1",
        artifact=str(root),
        revision="fixed-test-revision",
        artifact_sha256=(file_sha256(manifest_path) if manifest_path.is_file() else "0" * 64),
        tangent_convention=small_strain_tangent_convention(),
        parameter_schema=MaterialParameterSchema(
            name="denim_v1",
            version="1.0.0",
            parameters=(
                MaterialParameter("young", "Pa", lower=0.0, description="Young's modulus."),
                MaterialParameter(
                    "poisson",
                    "1",
                    lower=-1.0,
                    upper=0.5,
                    description="Poisson ratio.",
                ),
                MaterialParameter(
                    "yield_stress",
                    "Pa",
                    lower=0.0,
                    description="Initial yield stress.",
                ),
            ),
        ),
        parameters={
            "young": 190.0e9,
            "poisson": 0.3,
            "yield_stress": 280.0e6,
        },
        state_schema=state_schema(channels),
        required_inputs=("strain", "state", "parameters"),
        capabilities=(
            "stress",
            "state",
            "batch",
            "energy",
            "diagnostics",
            "consistent_tangent",
        ),
        dtype_policy="float64",
        applicability_domain={
            "policy": "report_without_silent_fallback",
            "maximum_absolute_strain": 0.03,
            "maximum_peeq": 0.03,
        },
        dataset={
            "id": "tests/material-paths",
            "revision": "fixed-dataset-revision",
        },
        provenance={
            "model_name": "denim-expanded",
            "model_version": "1.1.0",
        },
    )


def _material(tmp_path, *, channels=2):
    register_architecture("denim.v1", load_denim_v1, replace=True)
    provider = TorchConstitutiveProvider()
    material = provider.create(_spec(_bundle(tmp_path, channels=channels), channels=channels))
    return provider, material


def test_double_weights_and_rng_survive_provider_loading(tmp_path):
    from agentfem_learning.learned_constitutive.torch_runtime import TorchRuntime

    def precise(state):
        for value in state.values():
            value.fill_(1.0 + 2.0**-36)

    root = _bundle(tmp_path, modify=precise, options={"direction_iterations": 7})
    bundle = load_model_bundle(root)
    before = torch.get_rng_state()
    material = load_denim_v1(bundle, TorchRuntime())
    assert torch.equal(before, torch.get_rng_state())
    for tensor in material.law.state_dict().values():
        assert tensor.dtype == torch.float64
        assert torch.all(tensor == 1.0 + 2.0**-36)
    assert material.runtime_evidence()["integration_controls"]["direction_iterations"] == 7
    bundle.weights_path.write_bytes(b"changed after verification")
    with pytest.raises(ModelBundleError, match="changed"):
        load_denim_v1(bundle, TorchRuntime())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.0e60])
def test_invalid_or_overflowing_weights_do_not_enter_cache(tmp_path, value):
    from agentfem_learning.learned_constitutive.torch_runtime import TorchRuntime

    root = _bundle(tmp_path, modify=lambda state: next(iter(state.values())).fill_(value))
    with pytest.raises(ModelBundleError, match="weight"):
        load_denim_v1(load_model_bundle(root), TorchRuntime(dtype="float32"))


@pytest.mark.parametrize(
    "option",
    [
        {"channels": True},
        {"direction_iterations": 0},
        {"bisection_iterations": 2.5},
        {"unsupported": 3},
    ],
)
def test_denim_rejects_ambiguous_controls(tmp_path, option):
    from agentfem_learning.learned_constitutive.torch_runtime import TorchRuntime

    with pytest.raises(ModelBundleError, match="architecture"):
        load_denim_v1(load_model_bundle(_bundle(tmp_path, options=option)), TorchRuntime())


def test_runtime_rejects_unsupported_precision_and_device(monkeypatch):
    from agentfem_learning.learned_constitutive.torch_runtime import (
        TorchRuntime,
        TorchRuntimeUnavailable,
    )

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(TorchRuntimeUnavailable, match="float64"):
        TorchRuntime(device="mps").resolve()
    with pytest.raises(TorchRuntimeUnavailable, match="AFM-LEARNING-RUNTIME-001"):
        TorchRuntime(device="meta").resolve()


@pytest.mark.parametrize(
    "constraint",
    [
        "agentfem-learning>=999",
        "other",
        "not a requirement",
        "agentfem-learning; os_name=='posix'",
    ],
)
def test_provider_validates_offline_compatibility_before_loading(tmp_path, constraint):
    root = _bundle(tmp_path, amend=lambda m: m.update(provider_compatibility=constraint))
    provider = TorchConstitutiveProvider()
    with pytest.raises(ModelBundleError, match="requires|requirement"):
        provider.create(_spec(root))
    with pytest.raises(ModelBundleError, match="requires|requirement"):
        provider.evidence(_spec(root))
    assert not provider._cache


def test_debug_tangent_does_not_qualify_for_implicit_step(tmp_path):
    root = _bundle(
        tmp_path, amend=lambda m: m["capabilities"].update(tangent="finite_difference_debug")
    )
    with pytest.raises(ModelBundleError, match="capabilities"):
        TorchConstitutiveProvider().create(_spec(root))


def test_manifest_cannot_repeat_or_hide_bad_values(tmp_path):
    root = _bundle(tmp_path, amend=lambda m: m.update(note={"nested": float("inf")}))
    with pytest.raises(ModelBundleError, match="Non-finite"):
        load_model_bundle(root)
    (root / "model.json").write_text('{"x":{"a":1,"a":2}}')
    with pytest.raises(ModelBundleError, match="Duplicate"):
        load_model_bundle(root)


def test_bundle_checksum_failure_is_fail_closed(tmp_path):
    root = _bundle(tmp_path)
    record = json.loads((root / "model.json").read_text())
    record["weights_sha256"] = "0" * 64
    (root / "model.json").write_text(json.dumps(record))
    with pytest.raises(ModelBundleError, match="checksum mismatch"):
        load_model_bundle(root)


def test_bundle_schema_and_nested_manifest_are_immutable(tmp_path):
    bundle = load_model_bundle(_bundle(tmp_path))
    assert bundle.summary()["schema"] == "agentfem.learned_constitutive.bundle"
    assert bundle.summary()["schema_version"] == "1.0.0"
    with pytest.raises(TypeError):
        bundle.manifest["architecture"]["channels"] = 7


def test_legacy_migration_authenticates_source_checkpoint(tmp_path):
    checkpoint = tmp_path / "trusted.pt"
    torch.save(DENIM(channels=2).double().state_dict(), checkpoint)
    with pytest.raises(ValueError, match="checkpoint checksum mismatch"):
        convert_legacy_checkpoint(
            checkpoint,
            tmp_path / "rejected",
            channels=2,
            expected_checkpoint_sha256="0" * 64,
        )
    expected = file_sha256(checkpoint)
    root = convert_legacy_checkpoint(
        checkpoint,
        tmp_path / "accepted",
        channels=2,
        model_revision="fixed-test-revision",
        expected_checkpoint_sha256=expected,
    )
    bundle = load_model_bundle(root)
    assert bundle.summary()["source_checkpoint_sha256"] == expected
    assert bundle.summary()["model_revision"] == "fixed-test-revision"


def test_missing_architecture_has_stable_error_code():
    with pytest.raises(
        ArchitectureRegistryError,
        match="AFM-LEARNING-ARCHITECTURE-001",
    ):
        architecture_loader("tests.not-registered")


def test_state_schema_tracks_memory_channels():
    assert state_schema(1).size == 19
    assert state_schema(2).size == 25
    assert state_schema(4).size == 37


def test_provider_rejects_missing_bundle_and_state_schema_mismatch(tmp_path):
    provider = TorchConstitutiveProvider()
    with pytest.raises(ModelBundleError, match="must contain model.json"):
        provider.create(_spec(tmp_path / "missing"))
    root = _bundle(tmp_path / "mismatch", channels=2)
    register_architecture("denim.v1", load_denim_v1, replace=True)
    with pytest.raises(ModelBundleError, match="State schema differs"):
        provider.create(_spec(root, channels=1))


def test_provider_rejects_model_identity_mismatch(tmp_path):
    root = _bundle(tmp_path)
    specification = _spec(root)
    specification = LearnedConstitutiveSpec.from_summary(
        {
            **specification.summary(),
            "provenance": {
                **specification.provenance,
                "model_version": "9.9.9",
            },
        }
    )
    with pytest.raises(ModelBundleError, match="model version differs"):
        TorchConstitutiveProvider().create(specification)


def test_scalar_batch_and_autodiff_tangent(tmp_path):
    provider, material = _material(tmp_path)
    schema = material.state_schema
    parameters = {"young": 190.0e9, "poisson": 0.3, "yield_stress": 280.0e6}
    strain_vectors = np.asarray(
        [
            [2.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2.4e-3, -4.0e-4, 0.0, 2.0e-4, 0.0, 0.0],
        ]
    )
    strains = np.zeros((2, 3, 3))
    strains[:, 0, 0] = strain_vectors[:, 0]
    strains[:, 1, 1] = strain_vectors[:, 1]
    strains[:, 2, 2] = strain_vectors[:, 2]
    strains[:, 0, 1] = strains[:, 1, 0] = strain_vectors[:, 3]
    strains[:, 1, 2] = strains[:, 2, 1] = strain_vectors[:, 4]
    strains[:, 0, 2] = strains[:, 2, 0] = strain_vectors[:, 5]
    request = SmallStrainMaterialPointBatchInput(
        strain_old=np.zeros_like(strains),
        strain_new=strains,
        time=1.0,
        time_increment=1.0,
        parameters=parameters,
        state_old=np.repeat(schema.initial_state()[None, :], 2, axis=0),
        state_schema=schema,
        parameter_schema=material.parameter_schema,
    )
    response = material.update_batch(request)
    assert response.cauchy_stress.shape == (2, 3, 3)
    assert response.consistent_tangent.shape == (2, 6, 6)
    assert response.state_new.shape == (2, 25)
    assert np.all(response.stored_energy_density >= 0.0)
    assert set(response.stored_energy_density_components) == {
        "ELASTIC_STORAGE",
        "ISOTROPIC_HARDENING_STORAGE",
        "KINEMATIC_HARDENING_STORAGE",
    }
    assert "plastic_work_increment" in response.diagnostics[0]
    assert "modeled_dissipation_increment" in response.diagnostics[0]
    point = request.point(0)
    scalar = material.update(point)
    np.testing.assert_allclose(scalar.cauchy_stress, response.cauchy_stress[0])
    np.testing.assert_allclose(scalar.state_new, response.state_new[0])
    assert scalar.stored_energy_density_components == {
        name: pytest.approx(values[0])
        for name, values in response.stored_energy_density_components.items()
    }
    check = check_small_strain_material_tangent(
        material,
        point,
        relative_step=1.0e-8,
        tolerance=2.0e-5,
    )
    assert check.accepted, check.summary()
    requested = _bundle(tmp_path / "evidence")
    evidence = provider.evidence(_spec(requested))
    assert evidence["offline_runtime"] is True
    assert evidence["framework"] == "pytorch"
    assert requested.is_dir()


def test_plastic_reversal_tangent_uses_the_consistency_equation(tmp_path):
    _, material = _material(tmp_path, channels=3)
    schema = material.state_schema

    def request(old,new,state):
        return SmallStrainMaterialPointInput(
            strain_old=old, strain_new=new, state_old=state,
            time=1.,time_increment=1.,state_schema=schema,
            parameter_schema=material.parameter_schema,
            parameters={"young":190e9,"poisson":0.3,"yield_stress":280e6},
        )

    strain = np.diag([0.005, -0.002, -0.001])
    first = material.update(request(np.zeros((3,3)),strain,schema.initial_state()))
    reverse = -strain
    reverse[0,1]=reverse[1,0]=0.0012
    point = request(strain,reverse,first.state_new)
    check = check_small_strain_material_tangent(material,point,relative_step=1.e-8,tolerance=2.e-5)
    assert check.accepted,check.summary()
    expected = material.update(point)
    assert expected.diagnostics["plastic_increment"] > 0
    with torch.inference_mode():
        repeated = material.update(point)
    np.testing.assert_allclose(repeated.consistent_tangent,expected.consistent_tangent)
    assert material.runtime_evidence()["integration_controls"]["return_mapping"] == "bracket_secant_implicit_v1"


def test_unconverged_root_cannot_supply_an_implicit_tangent(tmp_path):
    from agentfem_learning.learned_constitutive.torch_runtime import TorchRuntime

    bundle = load_model_bundle(_bundle(tmp_path, options={"bisection_iterations":1}))
    material = load_denim_v1(bundle,TorchRuntime())
    point = SmallStrainMaterialPointInput(
        strain_old=np.zeros((3,3)),strain_new=np.diag([.01,-.005,-.005]),
        time=1.,time_increment=1.,state_old=material.state_schema.initial_state(),
        state_schema=material.state_schema,parameter_schema=material.parameter_schema,
        parameters={"young":190e9,"poisson":.3,"yield_stress":280e6},
    )
    with pytest.raises(RuntimeError,match="consistency root"):
        material.update(point)


def test_elastic_origin_tangent_is_finite(tmp_path):
    _, material = _material(tmp_path)
    point = SmallStrainMaterialPointInput(
        strain_old=np.zeros((3, 3)),
        strain_new=np.zeros((3, 3)),
        time=0.0,
        time_increment=1.0,
        parameters={"young": 190.0e9, "poisson": 0.3, "yield_stress": 280.0e6},
        state_old=material.state_schema.initial_state(),
        state_schema=material.state_schema,
        parameter_schema=material.parameter_schema,
    )
    response = material.update(point)
    assert np.all(np.isfinite(response.consistent_tangent))
    check = check_small_strain_material_tangent(
        material,
        point,
        relative_step=1.0e-9,
        tolerance=1.0e-7,
    )
    assert check.accepted, check.summary()


def test_provider_caches_one_loaded_model(tmp_path):
    root = _bundle(tmp_path)
    specification = _spec(root)
    register_architecture("denim.v1", load_denim_v1, replace=True)
    provider = TorchConstitutiveProvider()
    assert provider.create(specification) is provider.create(specification)


def test_synchronized_batch_matches_single_histories(tmp_path, monkeypatch):
    from agentfem.constitutive import MaterialApplicabilityError

    from agentfem_learning.learned_constitutive import run_small_strain_material_histories

    material = _history_material(tmp_path)

    def path(scale, end=1.0):
        strain = np.array([0., scale, -scale])[:, None, None] * np.diag([1., -.5, -.5])
        return material_strain_path([0., .5, end], strain, name="cycle")

    paths = (path(.0001), path(.003))
    singles = [run_small_strain_material_history(material, p) for p in paths]
    original = material.update_batch
    calls = []
    def count(request):
        calls.append(request.point_count)
        return original(request)

    monkeypatch.setattr(material, "update_batch", count)
    batch = run_small_strain_material_histories(material, paths)
    assert calls == [2, 2, 2]
    for a, b in zip(batch, singles, strict=True):
        assert a.accepted and a.applicability == b.applicability
        for name in ("stress", "state", "stored_energy_density", "dissipation_density_increment"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-10)
    with pytest.raises(ValueError, match="coordinate"):
        run_small_strain_material_histories(material, (paths[0], path(.003, 2.)))
    assert len(calls) == 3
    with pytest.raises(MaterialApplicabilityError):
        run_small_strain_material_histories(material, (paths[0], path(.032)))
    again = run_small_strain_material_histories(material, paths)
    np.testing.assert_array_equal(again[1].state, batch[1].state)


def _history_material(tmp_path):
    specification = _spec(_bundle(tmp_path))
    register_architecture("denim.v1", load_denim_v1, replace=True)
    provider = TorchConstitutiveProvider()
    learning.register_learned_constitutive_provider(
        learning.LearnedConstitutiveProvider(
            name=provider.name,
            version="test",
            factory=provider.create,
            architectures=("denim.v1",),
            capabilities=specification.capabilities,
        ),
        replace=True,
    )
    return materials.learned(specification)


def test_provider_neutral_history_uses_named_state_and_exact_path(tmp_path):
    material = _history_material(tmp_path)
    strain = np.zeros((3, 3, 3))
    strain[1, 0, 0] = 1.0e-4
    strain[1, 1, 1] = strain[1, 2, 2] = -0.5e-4
    strain[2] = 2.0 * strain[1]
    path = material_strain_path([0.0, 0.5, 1.0], strain, name="test_path")
    response = run_small_strain_material_history(material, path)

    assert response.accepted
    assert response.stress.shape == (3, 3, 3)
    assert response.state_variable("peeq").shape == (3,)
    assert response.summary()["path"]["fingerprint"] == path.fingerprint


def test_denim_provider_drives_global_implicit_step(tmp_path):
    shared_tmp = Path(
        MPI.COMM_WORLD.bcast(
            str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None,
            root=0,
        )
    )
    root = _bundle(shared_tmp) if MPI.COMM_WORLD.rank == 0 else shared_tmp / "bundle"
    MPI.COMM_WORLD.barrier()
    specification = _spec(root)
    register_architecture("denim.v1", load_denim_v1, replace=True)
    provider = TorchConstitutiveProvider()
    learning.register_learned_constitutive_provider(
        learning.LearnedConstitutiveProvider(
            name=provider.name,
            version="test",
            factory=provider.create,
            architectures=("denim.v1",),
            capabilities=specification.capabilities,
        ),
        replace=True,
    )
    learned = materials.learned(specification)
    domain = dolfinx_mesh.create_box(
        MPI.COMM_WORLD,
        [np.zeros(3), np.asarray((1.0, 0.2, 0.2))],
        [2, 1, 1],
        cell_type=dolfinx_mesh.CellType.tetrahedron,
    )
    model = models.create(
        study=studies.static_solid(dimension=3, nonlinear=True),
        mesh=domain,
    )
    displacement = model.field(fields.displacement(domain))
    model.material(learned)
    model.fix(displacement, on=mesh.face(domain, axis="x", value=0.0), component=0)
    model.fix(displacement, on=mesh.face(domain, axis="y", value=0.0), component=1)
    model.fix(displacement, on=mesh.face(domain, axis="z", value=0.0), component=2)
    model.fix(
        displacement,
        on=mesh.face(domain, axis="x", value=1.0),
        component=0,
        value=1.0e-6,
    )
    step = model.step(
        target=displacement,
        material=learned,
        incrementation=steps.fixed(2),
        solver_options=solvers.newton(maximum_iterations=10, line_search="basic"),
        progress=False,
    )
    step.solve(until=0.5)
    checkpoint = step.save_checkpoint(shared_tmp / "denim-global")
    step.solve()
    reference = displacement.value.x.array.copy()
    step.load_checkpoint(checkpoint)
    assert step.accepted_load_factor == pytest.approx(0.5)
    step.solve()
    result = step.solve_result()

    assert step.last_solve_info.completed_step
    np.testing.assert_allclose(displacement.value.x.array, reference)
    assert result.metadata["learned_constitutive"]["specification_fingerprint"] == (
        specification.fingerprint
    )
    assert result.fields["S"].location == "quadrature_points"
    assert result.fields["peeq"].location == "quadrature_points"
    assert result.fields["SENER_CELL"].location == "cells"
    assert np.max(np.abs(displacement.value.x.array)) == pytest.approx(1.0e-6)


def test_nonfinite_or_mismatched_state_is_rejected(tmp_path):
    _, material = _material(tmp_path)
    schema = material.state_schema
    with pytest.raises(ValueError, match="state_old"):
        SmallStrainMaterialPointInput(
            strain_old=np.zeros((3, 3)),
            strain_new=np.zeros((3, 3)),
            time=1.0,
            time_increment=1.0,
            parameters={"young": 1.0, "poisson": 0.3, "yield_stress": 1.0},
            state_old=np.full(schema.size, np.nan),
            state_schema=schema,
            parameter_schema=material.parameter_schema,
        )
