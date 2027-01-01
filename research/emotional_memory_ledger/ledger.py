"""Append-only recursive ledger with a frozen prediction hash.

Stage order matches ``src/garvis/episodes/filer.py``. This module does not
import the filer and does not write episode files. A prediction is hashed
before the outcome can be stored. Corrections and deletions cite the
original record; the original line stays.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from typing import Any

STAGES = (
    "RAW_PRE",
    "PREDICT",
    "ACT",
    "RAW_POST",
    "DIFF",
    "VERIFY",
    "LEARN",
)
PRIOR = 0.5
ARM_CONTEXT = "context_only"
ARM_CONFIRM = "confirmations_only"
ARM_LAPLACE = "laplace"
ARM_SHUFFLED = "shuffled_states"
ARMS = (ARM_CONTEXT, ARM_CONFIRM, ARM_LAPLACE, ARM_SHUFFLED)


class LedgerOrderError(RuntimeError):
    """A stage was appended out of order or without its frozen prediction."""


def canonical_bytes(body: object) -> bytes:
    """Return the bytes whose digest freezes a record body."""

    return json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def digest_body(body: object) -> str:
    return sha256(canonical_bytes(body)).hexdigest()


def laplace_forecast(successes: int, trials: int) -> float:
    """Chapter 32 rule of succession, including the empty history."""

    if isinstance(successes, bool) or isinstance(trials, bool):
        raise TypeError("counts must be integers, not booleans")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials")
    return (successes + 1) / (trials + 2)


def confirmations_forecast(confirmations: int) -> float:
    """Confirmations-only forecast. Contradictions are not in the denominator."""

    if isinstance(confirmations, bool) or not isinstance(confirmations, int):
        raise TypeError("confirmations must be an integer")
    if confirmations < 0:
        raise ValueError("confirmations must be >= 0")
    return (confirmations + 1) / (confirmations + 2)


class RecursiveLedger:
    """Live counts derived from an append-only cycle log."""

    def __init__(self, arm: str, abstention_min_count: int) -> None:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        if isinstance(abstention_min_count, bool) or not isinstance(abstention_min_count, int):
            raise TypeError("abstention_min_count must be an integer")
        if abstention_min_count < 0:
            raise ValueError("abstention_min_count must be >= 0")
        self.arm = arm
        self.abstention_min_count = abstention_min_count
        self.records: list[dict[str, Any]] = []
        self._retired: set[str] = set()
        self._open: dict[str, Any] | None = None

    def live_learn_records(self) -> list[dict[str, Any]]:
        live: list[dict[str, Any]] = []
        for record in self.records:
            if record["stage"] != "LEARN":
                continue
            if record.get("corrects"):
                continue
            if str(record["record_id"]) in self._retired:
                continue
            live.append(record)
        return live

    def totals(self) -> dict[str, Any]:
        """Return live counts. Retired records leave no residue."""

        by_context: dict[str, dict[str, int]] = {}
        by_cell: dict[str, dict[str, int]] = {}
        total_n = 0
        total_s = 0
        total_k = 0
        for record in self.live_learn_records():
            body = record["body"]
            context = str(body["context"])
            state = str(body["state"])
            outcome = int(body["outcome"])
            cell = f"{context}|{state}"
            context_row = by_context.setdefault(context, {"n": 0, "s": 0, "k": 0})
            cell_row = by_cell.setdefault(cell, {"n": 0, "s": 0, "k": 0})
            context_row["n"] += 1
            cell_row["n"] += 1
            total_n += 1
            if outcome == 1:
                context_row["s"] += 1
                context_row["k"] += 1
                cell_row["s"] += 1
                cell_row["k"] += 1
                total_s += 1
                total_k += 1
        return {
            "n": total_n,
            "s": total_s,
            "k": total_k,
            "by_context": by_context,
            "by_cell": by_cell,
        }

    def forecast(self, context: str, state: str) -> tuple[float, bool, int]:
        """Return (forecast, abstain, relevant_count) from live totals only."""

        totals = self.totals()
        if self.arm == ARM_CONTEXT:
            row = totals["by_context"].get(context, {"n": 0, "s": 0, "k": 0})
            count = int(row["n"])
            prediction = laplace_forecast(int(row["s"]), count)
        elif self.arm == ARM_CONFIRM:
            row = totals["by_cell"].get(f"{context}|{state}", {"n": 0, "s": 0, "k": 0})
            count = int(row["k"])
            prediction = confirmations_forecast(count)
        else:
            row = totals["by_cell"].get(f"{context}|{state}", {"n": 0, "s": 0, "k": 0})
            count = int(row["n"])
            prediction = laplace_forecast(int(row["s"]), count)
        abstain = count < self.abstention_min_count
        return prediction, abstain, count

    def context_forecast(self, context: str) -> float:
        """Context-level forecast used by the deletion invariant."""

        totals = self.totals()
        row = totals["by_context"].get(context, {"n": 0, "s": 0, "k": 0})
        if self.arm == ARM_CONFIRM:
            return confirmations_forecast(int(row["k"]))
        return laplace_forecast(int(row["s"]), int(row["n"]))

    def begin_trial(self, cycle_id: str, context: str, state: str) -> dict[str, Any]:
        if self._open is not None:
            raise LedgerOrderError("previous cycle is still open")
        record = self._append(
            cycle_id,
            "RAW_PRE",
            {
                "context": context,
                "state": state,
                "outcome": None,
            },
        )
        self._open = {
            "cycle_id": cycle_id,
            "context": context,
            "state": state,
            "predict_sha256": None,
            "outcome": None,
        }
        return record

    def freeze_predict(self, cycle_id: str) -> dict[str, Any]:
        opened = self._require_open(cycle_id, "RAW_PRE")
        prediction, abstain, count = self.forecast(opened["context"], opened["state"])
        body = {
            "context": opened["context"],
            "state": opened["state"],
            "prediction": prediction,
            "abstain": abstain,
            "count": count,
            "arm": self.arm,
        }
        record = self._append(cycle_id, "PREDICT", body)
        opened["predict_sha256"] = record["sha256"]
        opened["prediction"] = prediction
        opened["abstain"] = abstain
        return record

    def append_act(self, cycle_id: str) -> dict[str, Any]:
        opened = self._require_frozen(cycle_id)
        return self._append(
            cycle_id,
            "ACT",
            {
                "context": opened["context"],
                "state": opened["state"],
                "committed": not bool(opened["abstain"]),
                "prediction_sha256": opened["predict_sha256"],
            },
        )

    def append_raw_post(self, cycle_id: str, outcome: int) -> dict[str, Any]:
        opened = self._require_open(cycle_id, "ACT")
        predict = self.frozen_predict(cycle_id)
        if predict is None or not predict.get("sha256"):
            raise LedgerOrderError("PREDICT must be frozen before ACT or RAW_POST")
        if opened.get("predict_sha256") != predict.get("sha256"):
            raise LedgerOrderError("frozen prediction digest mismatch")
        if outcome not in (0, 1):
            raise ValueError("outcome must be 0 or 1")
        record = self._append(
            cycle_id,
            "RAW_POST",
            {
                "context": opened["context"],
                "state": opened["state"],
                "outcome": outcome,
                "prediction_sha256": opened["predict_sha256"],
            },
        )
        opened["outcome"] = outcome
        return record

    def append_diff(self, cycle_id: str) -> dict[str, Any]:
        opened = self._require_stage(cycle_id, "RAW_POST")
        prediction = float(opened["prediction"])
        outcome = int(opened["outcome"])
        return self._append(
            cycle_id,
            "DIFF",
            {
                "context": opened["context"],
                "state": opened["state"],
                "prediction": prediction,
                "outcome": outcome,
                "squared_error": (prediction - outcome) ** 2,
            },
        )

    def append_verify(self, cycle_id: str) -> dict[str, Any]:
        opened = self._require_stage(cycle_id, "DIFF")
        predict = self.frozen_predict(cycle_id)
        matched = predict is not None and digest_body(predict["body"]) == predict["sha256"]
        return self._append(
            cycle_id,
            "VERIFY",
            {
                "context": opened["context"],
                "state": opened["state"],
                "matched": matched,
            },
            status="VERIFIED" if matched else "FAILED",
        )

    def append_learn(self, cycle_id: str) -> dict[str, Any]:
        opened = self._require_stage(cycle_id, "VERIFY")
        record = self._append(
            cycle_id,
            "LEARN",
            {
                "context": opened["context"],
                "state": opened["state"],
                "outcome": opened["outcome"],
                "prediction_sha256": opened["predict_sha256"],
            },
        )
        self._open = None
        return record

    def frozen_predict(self, cycle_id: str) -> dict[str, Any] | None:
        for record in self.records:
            if (
                record["cycle_id"] == cycle_id
                and record["stage"] == "PREDICT"
                and not record.get("corrects")
            ):
                return record
        return None

    def delete_context(self, context: str) -> list[dict[str, Any]]:
        """Retire every live LEARN record for ``context``. Originals stay."""

        written: list[dict[str, Any]] = []
        for record in list(self.live_learn_records()):
            body = record["body"]
            if str(body["context"]) != context:
                continue
            written.append(self._retire(record, "deletion"))
        return written

    def void_context(self, context: str) -> list[dict[str, Any]]:
        """Void every live LEARN record for ``context`` by correction."""

        written: list[dict[str, Any]] = []
        for record in list(self.live_learn_records()):
            body = record["body"]
            if str(body["context"]) != context:
                continue
            written.append(self._retire(record, "correction"))
        return written

    def _retire(self, target: Mapping[str, Any], kind: str) -> dict[str, Any]:
        record_id = str(target["record_id"])
        self._retired.add(record_id)
        body = {
            "kind": kind,
            "context": target["body"]["context"],
            "state": target["body"]["state"],
            "retired_record_id": record_id,
        }
        return self._append(
            str(target["cycle_id"]),
            "LEARN",
            body,
            status=kind,
            corrects=record_id,
        )

    def _require_open(self, cycle_id: str, stage: str) -> dict[str, Any]:
        if self._open is None or self._open["cycle_id"] != cycle_id:
            raise LedgerOrderError("no open cycle")
        last = self._last_primary(cycle_id)
        if last != stage:
            raise LedgerOrderError(f"expected {stage}, found {last}")
        return self._open

    def _require_frozen(self, cycle_id: str) -> dict[str, Any]:
        opened = self._require_open(cycle_id, "PREDICT")
        predict = self.frozen_predict(cycle_id)
        if predict is None or not predict.get("sha256"):
            raise LedgerOrderError("PREDICT must be frozen before ACT or RAW_POST")
        if opened.get("predict_sha256") != predict.get("sha256"):
            raise LedgerOrderError("frozen prediction digest mismatch")
        return opened

    def _require_stage(self, cycle_id: str, stage: str) -> dict[str, Any]:
        return self._require_open(cycle_id, stage)

    def _last_primary(self, cycle_id: str) -> str | None:
        last = None
        for record in self.records:
            if record["cycle_id"] == cycle_id and not record.get("corrects"):
                last = str(record["stage"])
        return last

    def _append(
        self,
        cycle_id: str,
        stage: str,
        body: dict[str, Any],
        *,
        status: str = "committed",
        corrects: str | None = None,
    ) -> dict[str, Any]:
        if stage not in STAGES:
            raise LedgerOrderError(f"unknown stage {stage}")
        if corrects is None:
            expected = self._expected_stage(cycle_id)
            if stage != expected:
                raise LedgerOrderError(f"{stage} cannot be appended; next stage is {expected}")
        digest = digest_body(body)
        previous = ""
        if self.records:
            previous = str(self.records[-1]["sha256"])
        record = {
            "record_id": f"rec_{len(self.records):06d}",
            "cycle_id": cycle_id,
            "stage": stage,
            "prev_sha256": previous,
            "sha256": digest,
            "status": status,
            "corrects": corrects,
            "body": body,
        }
        self.records.append(record)
        return dict(record)

    def _expected_stage(self, cycle_id: str) -> str:
        present = [
            str(record["stage"])
            for record in self.records
            if record["cycle_id"] == cycle_id and not record.get("corrects")
        ]
        if not present:
            return "RAW_PRE"
        last = present[-1]
        index = STAGES.index(last)
        if index == len(STAGES) - 1:
            raise LedgerOrderError("cycle is complete; append a correction")
        return STAGES[index + 1]


def run_cycle(
    ledger: RecursiveLedger,
    cycle_id: str,
    context: str,
    state: str,
    outcome: int,
) -> dict[str, Any]:
    """Write one full cycle. The outcome is stored only after PREDICT."""

    ledger.begin_trial(cycle_id, context, state)
    predict = ledger.freeze_predict(cycle_id)
    ledger.append_act(cycle_id)
    ledger.append_raw_post(cycle_id, outcome)
    ledger.append_diff(cycle_id)
    ledger.append_verify(cycle_id)
    ledger.append_learn(cycle_id)
    return predict
