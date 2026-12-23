from agentfem_learning import __version__
from agentfem_learning.neural_fields.xdem.extension import extension


def test_extension_identity_and_capabilities_are_explicit():
    assert extension.spec.name == "agentfem-learning.xdem"
    assert extension.spec.version == __version__
    assert "learning.neural_field.energy" in extension.spec.capabilities
    assert "fracture.williams_mode_iii_reference" in extension.spec.capabilities
    assert "fracture.williams_vector_reference" in extension.spec.capabilities
    assert "fracture.stress_intensity_extraction" in extension.spec.capabilities
    assert "fracture.xdem_d.finite_domain" in extension.spec.capabilities
    assert "fracture.xdem_d.multiple_cracks" in extension.spec.capabilities
    assert "fracture.xdem_d.per_tip_sif" in extension.spec.capabilities


def test_registered_material_is_visible_at_activation(monkeypatch):
    from types import SimpleNamespace

    from agentfem_learning.learned_constitutive import registry
    from agentfem_learning.learned_constitutive.extension import _register

    monkeypatch.setattr(registry, "_ARCHITECTURES", dict(registry._ARCHITECTURES))
    registry.register_architecture("laboratory.test", lambda bundle, runtime: None)
    providers = []
    _register(SimpleNamespace(add_learned_constitutive_provider=providers.append))
    assert providers[0].supports(SimpleNamespace(architecture="laboratory.test"))
    assert not providers[0].supports(SimpleNamespace(architecture="unknown"))
