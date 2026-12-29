"""Durable, local multi-round acquisitions. No queue, automatic retries or remote I/O."""

import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from agentfem import datasets, provenance

from .multifidelity import MultiFidelityFitter
from .neural_operators import merge_operator_datasets
from .neural_operators.acquisition import _credits, _digest


def _contract(study):
    return provenance.content_fingerprint(
        {
            "pool": study._pool_id,
            "adapter": study.adapter.scientific_contract,
            "partitions": [study.validation, study.calibration, study.test],
            "coarse": {
                k: f._revision
                for k, f in study.fitters.items()
                if isinstance(f, MultiFidelityFitter)
            },
        }
    )


@dataclass(frozen=True)
class AcquisitionLedger:
    """Single local study. Open with a separately retained identity, never reset on resume."""

    directory: Path
    identity: str

    def __post_init__(self):
        object.__setattr__(self, "directory", Path(self.directory).resolve())

    @classmethod
    def create(cls, directory, fitted, *, budget, costs=None):
        """Reserve total credits for *additional* labels, not training or online routing."""
        fitted._check()
        study = fitted.study
        ids = set(study._rows)
        if costs is not None and (not isinstance(costs, Mapping) or set(costs) != ids):
            raise ValueError("Supply integer costs for the entire pool.")
        contract = {
            "schema": "learning.acquisitions.v1",
            "instance": uuid4().hex,
            "study": _contract(study),
            "initial": fitted.training_id,
            "signature": fitted.signature.fingerprint,
            "budget": _credits(budget, 0),
            "costs": {k: _credits(costs[k], 1) for k in ids} if costs is not None else None,
        }
        ledger = cls(Path(directory).resolve(), provenance.content_fingerprint(contract))
        ledger.directory.mkdir(parents=True, exist_ok=False)
        with closing(sqlite3.connect(ledger.directory / "rounds.sqlite")) as db, db:
            db.execute("CREATE TABLE contract(data TEXT NOT NULL)")
            db.execute("INSERT INTO contract VALUES (?)", (json.dumps(contract),))
            db.execute("""CREATE TABLE rounds(
                plan TEXT PRIMARY KEY, receipt TEXT NOT NULL, status TEXT NOT NULL,
                addition TEXT, training TEXT, seconds REAL)""")
        return ledger

    @contextmanager
    def _transaction(self, *, write=False):
        path = Path(self.directory).resolve() / "rounds.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            [(encoded,)] = db.execute("SELECT data FROM contract")
            contract = json.loads(encoded)
            if provenance.content_fingerprint(contract) != self.identity:
                raise ValueError("Unexpected acquisition ledger identity.")
            rows = []
            current, remaining = contract["initial"], contract["budget"]
            for plan, raw, state, addition, training, seconds in db.execute(
                "SELECT * FROM rounds ORDER BY rowid"
            ):
                receipt = json.loads(raw)
                if (
                    receipt["fingerprint"] != plan
                    or _digest({k: v for k, v in receipt.items() if k != "fingerprint"}) != plan
                    or receipt["training_fingerprint"] != current
                    or receipt["budget"] != remaining
                    or receipt["spent"] > remaining
                    or state not in ("running", "failed", "abandoned", "completed")
                ):
                    raise ValueError("Inconsistent acquisition history.")
                remaining -= receipt["spent"]
                if state == "completed":
                    current = training
                rows.append(
                    {
                        "plan": plan,
                        "receipt": receipt,
                        "status": state,
                        "addition": addition,
                        "training": training,
                        "acquisition_seconds": seconds,
                    }
                )
            yield (
                db,
                contract,
                {
                    "identity": self.identity,
                    "initial": contract["initial"],
                    "training": current,
                    "budget": contract["budget"],
                    "remaining": remaining,
                    "spent": contract["budget"] - remaining,
                    "rounds": rows,
                },
            )

    def summary(self):
        """Include failed and interrupted debits; expose no training arrays."""
        with self._transaction() as (_, _, report):
            return report

    def restore(self, study, initial):
        """Rebuild the current training set from verified per-round deltas. No fitting."""
        with self._transaction() as (_, contract, report):
            if (
                _contract(study) != contract["study"]
                or initial.fingerprint != report["initial"]
            ):
                raise ValueError("Different study or seed data.")
        data = initial
        for row in report["rounds"]:
            if row["status"] != "completed":
                continue
            added = datasets.ScientificFieldDataset.read(
                self.directory / row["plan"] / "labels"
            )
            if added.fingerprint != row["addition"]:
                raise ValueError("Acquired labels changed.")
            data = merge_operator_datasets(data, added, name=f"{data.name}_acquired")
            if data.fingerprint != row["training"]:
                raise ValueError("Resumed training identity changed.")
        study._validate(data)
        return data

    @staticmethod
    def _check(fitted, contract, report):
        if (
            _contract(fitted.study) != contract["study"]
            or fitted.signature.fingerprint != contract["signature"]
            or fitted.training_id != report["training"]
        ):
            raise ValueError("Stale training or changed study.")
        if any(row["status"] == "running" for row in report["rounds"]):
            raise ValueError("Outstanding round; inspect the worker before abandoning it.")

    def _context(self, fitted):
        return {
            "ledger": self.identity,
            "models": {k: m.model_id for k, m in fitted.models.items()},
        }

    def propose(
        self,
        fitted,
        *,
        maximum_candidates,
        disagreement=True,
        batch_size=64,
        minimum_spacing=0.0,
    ):
        """Rank only unattempted cases under the outstanding total credit."""
        with self._transaction() as (_, contract, report):
            self._check(fitted, contract, report)
        blocked = {
            item["case_id"]
            for row in report["rounds"]
            if row["status"] != "completed"
            for item in row["receipt"]["selected"]
        }
        costs = contract["costs"]
        if costs is not None:
            costs = {k: costs[k] for k in fitted._eligible(blocked)}
        plan = fitted.propose(
            budget=report["remaining"],
            maximum_candidates=maximum_candidates,
            pending_ids=blocked,
            costs=costs,
            disagreement=disagreement,
            batch_size=batch_size,
            minimum_spacing=minimum_spacing,
        )
        receipt = plan.summary()
        del receipt["fingerprint"]
        return type(plan)._create({**receipt, "context": self._context(fitted)})

    def _finish(self, key, state, *, addition=None, training=None, seconds=None):
        with self._transaction(write=True) as (db, _, _):
            updated = db.execute(
                """UPDATE rounds SET status=?, addition=?, training=?, seconds=?
                   WHERE plan=? AND status='running'""",
                (state, addition, training, seconds, key),
            )
            if updated.rowcount != 1:
                raise ValueError("No corresponding outstanding round.")

    def abandon(self, *, expected_plan):
        """After confirming a worker has stopped, close its debit without refund."""
        self._finish(expected_plan, "abandoned")

    def refine(self, fitted, campaign, plan, *, expected_plan):
        """Recheck price and eligibility, debit, persist new labels, then fit."""
        fitted._approve(campaign, plan, expected_plan)
        receipt = plan.summary()
        if not plan.case_ids:
            raise ValueError("Cannot spend an empty selection.")
        destination = self.directory / expected_plan
        start = perf_counter()
        reserved = False

        def debit():
            nonlocal reserved
            with self._transaction(write=True) as (db, contract, report):
                self._check(fitted, contract, report)
                attempted = {
                    c["case_id"] for row in report["rounds"] for c in row["receipt"]["selected"]
                }
                prices = contract["costs"]
                if (
                    receipt["budget"] != report["remaining"]
                    or set(plan.case_ids) & attempted
                    or any(
                        c["cost"] != (prices[c["case_id"]] if prices else 1)
                        for c in receipt["selected"]
                    )
                ):
                    raise ValueError("Wrong remaining budget, attempted case or price.")
                if receipt.get("context") != self._context(fitted):
                    raise ValueError("Different ledger or candidate models; propose again.")
                db.execute(
                    "INSERT INTO rounds(plan,receipt,status) VALUES (?,?,'running')",
                    (expected_plan, json.dumps(receipt, allow_nan=False)),
                )
            reserved = True

        try:
            acquired = fitted.study.adapter.acquire(
                campaign,
                fitted.training,
                plan,
                output_directory=destination / "campaign",
                _reserve=debit,
            )
            data = acquired.training_dataset
            extra = data.subset(range(fitted.training.case_count, data.case_count))
            extra = replace(
                extra, metadata=data.metadata["dataset_lineage"]["addition_metadata"]
            )
            if extra.fingerprint != acquired.acquisition_fingerprint:
                raise ValueError("Unexpected acquisition fingerprint.")
            extra.write(destination / "labels")
        except BaseException:
            if reserved:
                self._finish(expected_plan, "failed", seconds=perf_counter() - start)
            raise
        self._finish(
            expected_plan,
            "completed",
            addition=extra.fingerprint,
            training=data.fingerprint,
            seconds=perf_counter() - start,
        )
        refined = fitted.study.fit(data)
        if refined.signature.fingerprint != fitted.signature.fingerprint:
            raise ValueError("Physical field signature changed during refinement.")
        return refined
