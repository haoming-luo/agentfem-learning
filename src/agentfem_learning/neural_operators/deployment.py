"""Restore a sealed field operator, retaining the scope of its acceptance."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from agentfem import learning, provenance

from ._contracts import check_identity


@dataclass(frozen=True)
class DeployedOperator:
    _predictor: object
    seal_id: str
    domain: object
    fallback: object = None

    def bind(self, signature, *, boundary_encoding, domain_revision, batching="native"):
        """Enter an independent field comparison, not a second routing layer.

        Supply the problem's own FieldSignature and an immutable revision for
        its domain predicate. Use a deployment without a solver fallback.
        Choose "single" to execute one case per forward pass, not one point.
        This changes model identity. Binding checks semantics, not accuracy.
        """
        from ._binding import bind

        return bind(
            self,
            signature,
            boundary_encoding=boundary_encoding,
            domain_revision=domain_revision,
            batching=batching,
        )

    def predict(
        self, fields, *, output_shapes, check=None, fallback_check=None,
        query_batch_size=None, **inputs,
    ):
        """Evaluate or fall back for the whole batch, preserving source identity."""
        if set(output_shapes) != set(self._predictor.output_names):
            raise ValueError("Expected outputs differ from the trained operator.")
        # Execution settings belong to the predictor, never to the domain or FEM callback.
        options = {}
        if query_batch_size is not None:
            if (
                type(query_batch_size) is not int or query_batch_size < 1
                or "geometry_configuration" not in self._predictor.record
            ):
                raise ValueError("query_batch_size requires GINO and a positive integer.")
            options["query_batch_size"] = query_batch_size
        return learning.predict_fields(
            {"fields": fields, **inputs},
            predict=lambda request: self._predictor.predict(**request, **options),
            domain=self.domain,
            fallback=self.fallback,
            output_shapes=output_shapes,
            check=check,
            **({"fallback_check": fallback_check} if fallback_check is not None else {}),
            diagnostics={"training_seal": self.seal_id, **options},
        )


def _check_field_claim(record, name, observable):
    """Require the same finite, per-case score in the claim and result ledger."""
    claim = next(c for c in record["verification"]["claims"] if c["name"] == name)
    values = [q["value"] for q in record["quantity_records"] if q["name"] == observable]
    tolerance = record["metadata"]["training_options"]["relative_l2_tolerance"]
    value = claim["actual"]
    if (
        claim["observable"] != observable
        or values != [value]
        or not all(type(v) in (int, float) and math.isfinite(v) for v in (value, tolerance))
        or tolerance <= 0
        or claim["expected"] != 0
        or claim["absolute_tolerance"] != tolerance
        or not 0 <= value <= tolerance
    ):
        raise ValueError(f"Inconsistent worst-case field evidence for {name}.")


def _check_training_record(record):
    meta = record["metadata"]
    report = record["verification"]
    coverage = meta["verification_coverage"]
    spec = meta["specification"]
    quality = meta["data_quality"]
    if "source_contract" in quality:
        check_identity(quality["source_contract"], spec, meta["dataset"]["fingerprint"])
    inputs = quality.get("model_inputs")
    if inputs is not None:
        expected = {
            name: quality[name]["unique_input_count"]
            for name in ("training", "validation", "test")
            if quality[name] is not None
        }
        if (
            inputs["unique_inputs"] != expected
            or inputs["dtype"] != meta["training_options"]["dtype"]
        ):
            raise ValueError("Operator input identities disagree at model precision.")
    declared = set(spec["required_checks"])
    required = declared | {"held_out_field_error", "operator_dataset_integrity"}
    if meta["method"] == "gino":
        required.add("permutation_equivariance")
    claims = report["claims"]
    passed = {c["name"] for c in claims if c["status"] == "passed"}
    splits = quality.get("partition_fingerprints")
    if splits is not None:
        identities = set()
        for key in ("training", "validation", "test"):
            digest = splits[key]
            if key == "test" and quality[key] is None and digest is None:
                continue
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or not set(digest) <= set("0123456789abcdef")
                or digest in identities
                or quality[key] is None
            ):
                raise ValueError(f"Missing, invalid or repeated operator {key} identity.")
            identities.add(digest)
    # A passed independent test does not validate a separate transfer claim.
    # A geometry probe may use validation; changed queries require test cases.
    test_transfers = []
    if meta["method"] == "gino":
        for claim in claims:
            name = claim["name"]
            if name not in {"geometry_transfer", "output_query_transfer"}:
                continue
            metric = "validation_maximum_case_relative_l2_error"
            if name != "geometry_transfer" or claim["observable"] != metric:
                metric = name + "_maximum_case_relative_l2_error"
                test_transfers.append(claim)
            _check_field_claim(record, name, metric)
    if test_transfers and quality["test"] is None:
        raise ValueError("Transfer evidence requires an independent test set.")
    # Old GINO exports may have already checked the entire test set
    # via the same worst-case metric under the transfer claim.
    if quality["test"] is not None and (splits is not None or not test_transfers):
        required.add("independent_test_error")
    if (
        record["status"] != "completed"
        or record["trust_level"] != "verified"
        or report["acceptable"] is not True
        or report["computed"] is not True
        or report["converged"] is not True
        or set(coverage["required"]) != declared
        or not declared <= set(coverage["implemented"])
        or coverage["missing"]
        or not required <= passed
        or len(passed) != len(claims)
    ):
        raise ValueError("Training evidence is incomplete or not accepted.")
    _check_field_claim(
        record, "held_out_field_error", "validation_maximum_case_relative_l2_error"
    )
    if "independent_test_error" in passed:
        _check_field_claim(
            record, "independent_test_error", "test_maximum_case_relative_l2_error"
        )
    if test_transfers:
        scores = [
            q["value"]
            for q in record["quantity_records"]
            if q["name"] == "test_maximum_case_relative_l2_error"
        ]
        for c in test_transfers:
            if scores != [c["actual"]]:
                raise ValueError("Transfer claim does not cover the independent test score.")


def _check_state(record, meta):
    # JSON records lists; tensor checkpoints preserve tuples.
    spec = meta["specification"]
    method = meta["method"]
    configuration = record["model_configuration"]
    if (
        record["dataset_fingerprint"] != meta["dataset"]["fingerprint"]
        or configuration["architecture"] != method
        or configuration.get("dtype", "float32") != meta["training_options"]["dtype"]
        or configuration.get("dtype", "float32") != meta["training"]["dtype"]
        or spec["architecture"] != method
        or json.loads(json.dumps(record["specification"], allow_nan=False)) != spec
        or record["data_quality"] != meta["data_quality"]
        or list(record["parameter_names"]) != spec["parameter_inputs"]
        or list(record["input_names"]) != [f["name"] for f in spec["inputs"]]
        or list(record["output_names"]) != [f["name"] for f in spec["outputs"]]
        or (
            method == "gino"
            and (
                json.loads(json.dumps(record["geometry_configuration"])) != meta["geometry"]
                or meta["training_options"].get("output_centering", "channel")
                != meta["geometry"].get("output_centering", "channel")
            )
        )
    ):
        raise ValueError("Operator and training evidence disagree.")


def load_operator(
    manifest,
    *,
    domain,
    fallback=None,
    device="cpu",
    expected_seal=None,
    expected_partitions=None,
):
    """Load a trusted local result, not a loose checkpoint or an executable model.

    A seal detects changes, not authorship. Pin expected_seal from a trusted
    release when exchanging a result between machines.
    To compare candidates, pin actual training and validation fingerprints
    and pass test=None if models must not have seen any test data.
    """
    if not hasattr(learning, "predict_fields"):
        raise RuntimeError("Guarded inference requires AgentFEM learning.predict_fields.")
    if not callable(domain) or (fallback is not None and not callable(fallback)):
        raise TypeError("Provide a domain predicate and an optional callable fallback.")
    path = Path(manifest).resolve()
    raw = path.read_bytes()
    record = json.loads(raw)
    seal = provenance.verify_manifest(path)
    if not seal.verified or record["provenance_seal"]["seal_id"] != seal.seal_id:
        raise ValueError("Operator result integrity check failed.")
    if expected_seal is not None and seal.seal_id != expected_seal:
        raise ValueError("Unexpected operator seal.")
    meta = record["metadata"]
    _check_training_record(record)
    if expected_partitions is not None:
        if not isinstance(expected_partitions, dict) or set(expected_partitions) != {
            "training",
            "validation",
            "test",
        }:
            raise ValueError("Pin all three partition identities; use None for absent test.")
        if meta["data_quality"].get("partition_fingerprints") != expected_partitions:
            raise ValueError("Unexpected operator dataset partitions.")
    states = [a for a in record["provenance_seal"]["artifacts"] if a["name"] == "model_state"]
    if len(states) != 1 or states[0]["path"] != "operator_state.pt":
        raise ValueError("Expected one local operator_state.pt.")
    state = path.parent / "operator_state.pt"
    if state.is_symlink() or meta["method"] not in {"fno", "tfno", "gino"}:
        raise ValueError("Unsupported operator artifact.")
    from .neuraloperator import load_predictor

    predictor = load_predictor(state, device=device, expected_sha256=states[0]["sha256"])
    _check_state(predictor.record, meta)
    if path.read_bytes() != raw:
        raise ValueError("Operator and training evidence disagree.")
    return DeployedOperator(predictor, seal.seal_id, domain, fallback)
