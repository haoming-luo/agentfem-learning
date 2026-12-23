import numpy as np
import pytest

from agentfem_learning.neural_operators.neuraloperator._errors import field_errors
from agentfem_learning.neural_operators.neuraloperator.api import (
    _real_array,
    _validate_normalization,
)


@pytest.mark.parametrize("bad", [[1 + 1j], ["2.0"], [True]])
def test_real_operators_do_not_coerce_nonphysical_channels(bad):
    with pytest.raises(ValueError, match="real numeric"):
        _real_array(bad, "pressure")


@pytest.mark.parametrize("arch", ["fno", "tfno", "gino"])
def test_normalization_cannot_broadcast_to_wrong_channels(arch):
    shape = (1, 1, 2) if arch == "gino" else (1, 2, 1, 1)
    data = {
        "model_configuration": {
            "architecture": arch,
            "in_channels": 2,
            "out_channels": 2,
            "gno_coord_dim": 2,
            "n_modes": [4, 4],
        },
        "coordinate_transform": {"lower": [0, 0], "upper": [1, 1]},
        "input_statistics": {"mean": np.zeros(shape), "scale": np.ones(shape)},
        "output_statistics": {"mean": np.zeros(shape), "scale": np.ones(shape)},
    }
    _validate_normalization(data)
    if arch == "gino":
        with pytest.raises(ValueError, match="coordinate transform"):
            _validate_normalization(
                {**data, "coordinate_transform": {"lower": [0, 0], "upper": [1, 0]}}
            )
    for bad in (np.zeros(shape), np.full(shape, np.inf), np.ones((1, 1, 1))):
        data["output_statistics"]["scale"] = bad
        with pytest.raises(ValueError, match="normalization"):
            _validate_normalization(data)


@pytest.mark.parametrize("scale", [1e-15, 1.0, 1e6])
def test_stress_must_not_mask_displacement_failure(scale):
    fields = {"vm": np.full((2, 1, 6), 1e9), "u": np.full((2, 2, 6), scale)}
    prediction = {**fields, "u": fields["u"].copy()}
    prediction["u"][0] = 0
    for per_case in (False, True):
        m = field_errors(prediction, fields, "validation", per_case=per_case)
        assert m["validation_relative_l2_error"] == pytest.approx(2**-0.5)
        if per_case:
            assert m["validation_maximum_case_relative_l2_error"] == 1
            assert m["validation_median_case_relative_l2_error"] == 0.5


def test_single_low_amplitude_failure_rejects_global_success():
    from agentfem_learning.neural_operators.neuraloperator.api import (
        NeuralOperatorTrainingOptions,
    )
    from agentfem_learning.neural_operators.neuraloperator.data_claims import held_out_claim
    from agentfem_learning.neural_operators.neuraloperator.gino import GINOTrainingOptions

    metrics = field_errors(
        {"u": [[100], [2]]}, {"u": [[100], [1]]}, "validation", per_case=True
    )
    assert metrics["validation_relative_l2_error"] < 0.01
    for cls in (NeuralOperatorTrainingOptions, GINOTrainingOptions):
        with pytest.raises(NotImplementedError, match="complex64"):
            cls(dtype="float64")
        claim = held_out_claim(metrics, cls())
        assert claim.actual == 1.0 and claim.status == "failed"
        for invalid in (np.inf, np.nan):
            with pytest.raises(ValueError, match="finite"):
                cls(relative_l2_tolerance=invalid)


def test_zero_reference_is_not_a_free_pass():
    with pytest.raises(ValueError, match="real numeric"):
        field_errors({"x": [[1 + 3j]]}, {"x": [[1]]}, "test", per_case=True)
    with pytest.raises(ValueError, match="field names"):
        field_errors({"x": [1], "extra": [3]}, {"x": [1]}, "test", per_case=True)
    fields = {"u": np.zeros((1, 2, 6))}
    assert field_errors(fields, fields, "x", per_case=True)["x_relative_l2_error"] == 0
    with pytest.raises(ValueError, match="zero"):
        field_errors({"u": fields["u"] + 1e-22}, fields, "x", per_case=True)


@pytest.mark.parametrize("dimension", [2, 3])
def test_coverage_matches_dense_for_both_cloud_orders(dimension):
    from agentfem_learning.neural_operators.neuraloperator.gino import (
        _maximum_nearest_distance,
        _tiled_distance,
    )

    rng = np.random.default_rng(17)
    x, y = rng.random((741, dimension)), rng.random((423, dimension))
    for queries, sources in [(x, y), (y, x)]:
        exact = np.linalg.norm(queries[:, None] - sources[None], axis=2).min(axis=1).max()
        assert _maximum_nearest_distance(queries, sources) == pytest.approx(exact)
        assert _tiled_distance(queries, sources, 411) == pytest.approx(exact)
    with pytest.raises(ValueError, match="nonempty"):
        _maximum_nearest_distance(x, y[:0])
