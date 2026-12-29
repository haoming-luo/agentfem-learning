"""Two fitted predictors, no coarse solver at inference time."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from agentfem import datasets, learning, provenance

from .neural_operators import paired_field_differences


@dataclass(frozen=True, eq=False)
class MultiFidelityFitter:
    """Fit a coarse emulator plus a signed fine-minus-coarse correction.

    Both recipes bind physical output names. fit_delta reads delta_<name>
    targets and must not enforce positivity or other absolute-field bounds.
    The training design may include more coarse cases than fine anchors.
    """

    coarse: datasets.ScientificFieldDataset
    fit_coarse: Callable
    fit_delta: Callable
    assumption: str
    _revision: str = field(init=False, repr=False)

    def __post_init__(self):
        if not callable(self.fit_coarse) or not callable(self.fit_delta):
            raise TypeError("Provide both coarse and residual fitters.")
        object.__setattr__(self, "_revision", self.coarse.fingerprint)

    def _check(self):
        if self._revision != self.coarse.fingerprint:
            raise ValueError("Coarse field data changed; construct a new fitter.")

    def _pool_ids(self, study):
        # Campaign IDs can differ across fidelities. Map *all* coarse
        # rows to the common physical design before either recipe runs.
        self._check()
        names = tuple(sorted(self.coarse.parameters))
        if set(names) != set(study.pool.parameter_space.names):
            raise ValueError("Require all pool parameters for coarse group isolation.")
        lookup = {tuple(c.parameters[n] for n in names): c.case_id for c in study.pool.cases}
        ids = []
        for i in range(self.coarse.case_count):
            values = tuple(self.coarse.parameters[n][i].item() for n in names)
            if values not in lookup:
                raise ValueError("Coarse design outside the study pool.")
            ids.append(lookup[values])
        if set(study._groups(ids)).intersection(study._groups(study.reserved)):
            raise ValueError("Coarse data overlap a reserved group.")
        return tuple(ids)

    def __call__(self, fine):
        self._check()
        delta = paired_field_differences(self.coarse, fine, assumption=self.assumption)
        paired = delta.fingerprint
        base = self.fit_coarse(self.coarse)
        correction = self.fit_delta(delta)
        self._check()
        if delta.fingerprint != paired:
            raise ValueError("Residual targets changed during fitting.")
        if not all(isinstance(m, learning.FieldPredictor) for m in (base, correction)):
            raise TypeError("Require two bound field predictors.")
        signature = base.signature
        if replace(signature, output_bounds={}).fingerprint != correction.signature.fingerprint:
            raise ValueError("Expect signed residuals under the same physical field signature.")
        outputs = {x["name"]: x for x in fine.encodings if x["role"] == "output"}
        if set(outputs) != {x.name for x in signature.outputs}:
            raise ValueError("Physical output names differ from fine fields.")
        for spec in signature.outputs:
            item = outputs[spec.name]
            shape = fine.fields[spec.name].shape[1:]
            if (
                spec.unit != item["unit"]
                or tuple(item.get("components", ())) != spec.components
                or not (
                    spec.shape == shape or (not spec.components and shape == (1, *spec.shape))
                )
            ):
                raise ValueError("Output unit, components or shape differs from fine fields.")

        def predict(q):
            left, right = base(q), correction(q)
            return {
                k: np.add(
                    left[k], right[k], dtype=np.result_type(left[k], right[k], np.float64)
                )
                for k in left
            }

        revision = provenance.content_fingerprint(
            {
                "method": "additive-delta.v1",
                "pairs": paired,
                "coarse": base.model_id,
                "correction": correction.model_id,
            }
        )
        return signature.bind(predict, signature=signature, revision=revision)
