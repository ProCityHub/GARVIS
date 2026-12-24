"""One replayable episode per cycle, as append-only stage records.

Stages are committed in order: RAW_PRE, PREDICT, ACT, RAW_POST, DIFF,
VERIFY, LEARN. A correction is a later record that cites the original.
Files are opened for append only. Restart reads the last checkpoint and
any ACT receipt that has no LEARN after it.

PREDICT is hashed before ACT or RAW_POST can be committed. LEARN calls
``article_xix_math.rsi_transition`` and does not reimplement that gate.

Each episode has one nonce. Every record stores that nonce, the previous
record's sha256, and a chain digest of those fields. A later report whose
chain does not land on the current head is stale. Replaying a consumed
nonce is rejected by the heartbeat, not by a second RSI formula.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from garvis.article_xix_math import positive, rsi_transition
from garvis.raw_observation import encode_raw_scalar

STAGES = (
    "RAW_PRE",
    "PREDICT",
    "ACT",
    "RAW_POST",
    "DIFF",
    "VERIFY",
    "LEARN",
)
VERIFY_OUTCOMES = ("VERIFIED", "FAILED", "AMBIGUOUS")
SCHEMA_VERSION = "garvis.episode/1"
UNAVAILABLE = "unavailable"
_CYCLE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_AFTER_PREDICT = {"ACT", "RAW_POST", "DIFF", "VERIFY", "LEARN"}


class EpisodeOrderError(RuntimeError):
    """A stage was appended out of order or without its frozen prediction."""


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: str
    cycle_id: str
    record_id: str
    stage: str
    sha256: str
    status: str
    capture_time: str
    corrects: str | None


@dataclass(frozen=True)
class ActReceipt:
    cycle_id: str
    record_id: str
    sha256: str
    receipt: object
    capture_time: str
    authority: object


@dataclass(frozen=True)
class RestartView:
    last_checkpoint: Checkpoint | None
    outstanding_act: ActReceipt | None


def canonical_bytes(body: object) -> bytes:
    """Return the bytes whose digest freezes a record body."""

    return json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _json_ready(value: object) -> object:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return encode_raw_scalar(value)
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return {"unserializable": type(value).__name__}


def _code_version() -> str:
    from garvis import __version__

    return str(__version__)


def _stamp(value: str | None) -> str:
    if value is None:
        return UNAVAILABLE
    text = str(value).strip()
    return text if text else UNAVAILABLE


def _nonempty(value: str, label: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} is required")
    return text


def _positive_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        return positive(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


class EpisodeFiler:
    """Append-only episode directory beside a witness ledger."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.clock_epoch = "epoch_" + uuid.uuid4().hex
        self._origin_ns = time.perf_counter_ns()
        self._epoch_written = False
        self._recovery_index: dict[str, list[dict[str, object]]] | None = None

    @contextmanager
    def recovery_checkpoint_index(self) -> Iterator[None]:
        """Temporary read-only recovery snapshot."""
        if self._recovery_index is not None:
            raise RuntimeError("checkpoint recovery already active")
        index: dict[str, list[dict[str, object]]] = {}
        for row in self._checkpoints():
            identity = str(row.get("cycle_id"))
            index.setdefault(identity, []).append(row)
        self._recovery_index = index
        try:
            yield
        finally:
            self._recovery_index = None

    def append_raw_pre(
        self,
        cycle_id: str,
        *,
        body: object,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        references: list[str] | None = None,
        raw: bytes | None = None,
        source_ref: str | None = None,
    ) -> dict[str, object]:
        return self._append(
            cycle_id,
            "RAW_PRE",
            body=body,
            producing_component=producing_component,
            source=source,
            source_time=source_time,
            units=units,
            references=references,
            raw=raw,
            source_ref=source_ref,
            status="committed",
        )

    def append_predict(
        self,
        cycle_id: str,
        *,
        body: object,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        references: list[str] | None = None,
        raw: bytes | None = None,
        source_ref: str | None = None,
    ) -> dict[str, object]:
        """Freeze the prediction hash. ACT and RAW_POST cannot precede this."""

        return self._append(
            cycle_id,
            "PREDICT",
            body=body,
            producing_component=producing_component,
            source=source,
            source_time=source_time,
            units=units,
            references=references,
            raw=raw,
            source_ref=source_ref,
            status="committed",
        )

    def append_act(
        self,
        cycle_id: str,
        *,
        body: object,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        references: list[str] | None = None,
        raw: bytes | None = None,
        source_ref: str | None = None,
    ) -> dict[str, object]:
        self._require_frozen_predict(cycle_id)
        return self._append(
            cycle_id,
            "ACT",
            body=body,
            producing_component=producing_component,
            source=source,
            source_time=source_time,
            units=units,
            references=references,
            raw=raw,
            source_ref=source_ref,
            status="committed",
        )

    def append_raw_post(
        self,
        cycle_id: str,
        *,
        body: object,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        references: list[str] | None = None,
        raw: bytes | None = None,
        source_ref: str | None = None,
    ) -> dict[str, object]:
        self._require_frozen_predict(cycle_id)
        return self._append(
            cycle_id,
            "RAW_POST",
            body=body,
            producing_component=producing_component,
            source=source,
            source_time=source_time,
            units=units,
            references=references,
            raw=raw,
            source_ref=source_ref,
            status="committed",
        )

    def append_diff(
        self,
        cycle_id: str,
        *,
        body: object,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        references: list[str] | None = None,
    ) -> dict[str, object]:
        return self._append(
            cycle_id,
            "DIFF",
            body=body,
            producing_component=producing_component,
            source=source,
            source_time=source_time,
            units=units,
            references=references,
            status="committed",
        )

    def append_verify(
        self,
        cycle_id: str,
        *,
        outcome: str,
        body: object,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        references: list[str] | None = None,
    ) -> dict[str, object]:
        if outcome not in VERIFY_OUTCOMES:
            raise ValueError("VERIFY outcome must be VERIFIED, FAILED, or AMBIGUOUS")
        return self._append(
            cycle_id,
            "VERIFY",
            body=body,
            producing_component=producing_component,
            source=source,
            source_time=source_time,
            units=units,
            references=references,
            status=outcome,
        )

    def append_learn(
        self,
        cycle_id: str,
        *,
        previous: object,
        coherence: object,
        claim: str | None,
        memory_ref: str,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        hold_reason: str | None = None,
        corrects: str | None = None,
        references: list[str] | None = None,
    ) -> dict[str, object]:
        """Record the Article XIX transition, or the candidate and the hold reason.

        The verification string is the committed VERIFY outcome. Acceptance is
        whatever ``rsi_transition`` returns. A missing or non-positive previous
        RSI, or an undefined coherence, cannot move the state.
        """

        memory = _nonempty(memory_ref, "memory reference")
        if corrects:
            self._require_correction_target(cycle_id, "LEARN", corrects)
        outcome = self._verify_outcome(cycle_id)
        previous_ok = _positive_or_none(previous)
        coherence_ok = _positive_or_none(coherence)
        if previous_ok is None:
            transition = None
            accepted = False
            candidate = None
            reason = hold_reason or (
                "previous RSI is missing or not positive; Article XIX hold"
            )
        else:
            transition = rsi_transition(previous_ok, coherence_ok, outcome)
            accepted = bool(transition.updated)
            candidate = transition.candidate
            if accepted:
                if claim is None or not str(claim).strip():
                    raise ValueError("an accepted LEARN record requires a claim")
                reason = None
            else:
                reason = hold_reason or (
                    "coherence is undefined; Article XIX held the previous state"
                    if coherence_ok is None
                    else "Article XIX held the previous state"
                )
        if transition is None:
            state_transition = {
                "previous": previous,
                "candidate": None,
                "next_state": previous,
                "verification": outcome,
                "updated": False,
            }
        else:
            state_transition = asdict(transition)
        body: dict[str, object] = {
            "memory_ref": memory,
            "state_transition": state_transition,
        }
        if accepted:
            body["claim"] = str(claim).strip()
            status = "accepted"
        else:
            body["candidate"] = candidate
            body["reason"] = reason
            status = "held"
        return self._append(
            cycle_id,
            "LEARN",
            body=body,
            producing_component=producing_component,
            source=source,
            source_time=source_time,
            units=units,
            references=references,
            status=status,
            corrects=corrects,
        )

    def append_correction(
        self,
        cycle_id: str,
        stage: str,
        *,
        corrects: str,
        body: object,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        status: str | None = None,
        references: list[str] | None = None,
        raw: bytes | None = None,
        source_ref: str | None = None,
    ) -> dict[str, object]:
        """Append a record that cites the original. The original line stays."""

        if stage == "LEARN":
            raise EpisodeOrderError("LEARN corrections must go through append_learn")
        if stage not in STAGES:
            raise EpisodeOrderError(f"unknown stage {stage}")
        self._require_correction_target(cycle_id, stage, corrects)
        record_status = status or "correction"
        if stage == "VERIFY":
            if record_status not in VERIFY_OUTCOMES:
                raise ValueError("VERIFY outcome must be VERIFIED, FAILED, or AMBIGUOUS")
        elif stage in {"ACT", "RAW_POST"}:
            self._require_frozen_predict(cycle_id)
        return self._append(
            cycle_id,
            stage,
            body=body,
            producing_component=producing_component,
            source=source,
            source_time=source_time,
            units=units,
            references=references,
            raw=raw,
            source_ref=source_ref,
            status=record_status,
            corrects=corrects,
        )

    def frozen_predict(self, cycle_id: str) -> dict[str, object] | None:
        """Return the first committed PREDICT. Later corrections do not replace it."""

        for record in self.committed_records(cycle_id):
            if record["stage"] == "PREDICT" and not record.get("corrects"):
                return record
        return None

    def committed_records(self, cycle_id: str) -> list[dict[str, object]]:
        identity = self._cycle_id(cycle_id)
        if self._recovery_index is None:
            checkpoints = [
                row for row in self._checkpoints()
                if row.get("cycle_id") == identity
            ]
        else:
            checkpoints = self._recovery_index.get(identity, [])
        committed = {row["record_id"] for row in checkpoints}
        records: list[dict[str, object]] = []
        for stage in STAGES:
            for record in self._stage_lines(identity, stage):
                if record.get("record_id") in committed:
                    records.append(record)
        order = {
            row["record_id"]: index
            for index, row in enumerate(checkpoints)
        }
        records.sort(key=lambda record: order.get(str(record.get("record_id")), 0))
        return records

    def validate_chain(self, cycle_id: str) -> None:
        """Refuse a missing nonce, a mismatched nonce, or a broken link.

        ``replay`` already refuses a body whose stored hash moved. This check
        is the order and nonce half: each record must name the previous
        record's sha256 and the chain digest of that link.
        """

        records = self.replay(cycle_id)
        previous = ""
        nonce: str | None = None
        for record in records:
            record_nonce = record.get("episode_nonce")
            if not isinstance(record_nonce, str) or not record_nonce.strip():
                raise EpisodeOrderError("episode nonce missing")
            if nonce is None:
                nonce = record_nonce
            elif record_nonce != nonce:
                raise EpisodeOrderError("episode nonce mismatch")
            if record.get("prev_sha256") != previous:
                raise EpisodeOrderError("stale or broken hash chain")
            digest = record.get("sha256")
            if not isinstance(digest, str) or not digest:
                raise EpisodeOrderError("stale or broken hash chain")
            expected = chain_digest(previous, digest, record_nonce, str(record.get("stage")))
            if record.get("chain_sha256") != expected:
                raise EpisodeOrderError("stale or broken hash chain")
            previous = digest

    def replay(self, cycle_id: str) -> list[dict[str, object]]:
        """Return committed records and refuse a body whose stored hash moved."""

        records = self.committed_records(cycle_id)
        for record in records:
            if record.get("sha256_basis") != "body":
                continue
            digest = sha256(canonical_bytes(record.get("body"))).hexdigest()
            if digest != record.get("sha256"):
                raise EpisodeOrderError(
                    f"replay hash mismatch for {record.get('record_id')}"
                )
        return records

    def latest_committed_stage(self, cycle_id: str) -> str | None:
        records = [
            record
            for record in self.committed_records(cycle_id)
            if not record.get("corrects")
        ]
        if not records:
            return None
        return str(records[-1]["stage"])

    def restart_view(self) -> RestartView:
        """Read the last committed checkpoint and the outstanding ACT receipt."""

        checkpoints = self._checkpoints()
        last = _checkpoint(checkpoints[-1]) if checkpoints else None
        learned = {
            str(row.get("cycle_id"))
            for row in checkpoints
            if row.get("stage") == "LEARN"
        }
        outstanding: ActReceipt | None = None
        for row in checkpoints:
            if row.get("stage") != "ACT" or row.get("corrects"):
                continue
            cycle_id = str(row.get("cycle_id"))
            if cycle_id in learned:
                continue
            record = self._record_from_checkpoint(row)
            raw_body = record.get("body")
            body = raw_body if isinstance(raw_body, dict) else {}
            outstanding = ActReceipt(
                cycle_id=cycle_id,
                record_id=str(row.get("record_id")),
                sha256=str(row.get("sha256")),
                receipt=body.get("receipt"),
                capture_time=str(row.get("capture_time")),
                authority=body.get("authority"),
            )
        return RestartView(last, outstanding)

    def _append(
        self,
        cycle_id: str,
        stage: str,
        *,
        body: object,
        producing_component: str,
        source: str,
        source_time: str | None,
        units: str,
        references: list[str] | None,
        status: str,
        raw: bytes | None = None,
        source_ref: str | None = None,
        corrects: str | None = None,
    ) -> dict[str, object]:
        if self._recovery_index is not None:
            raise RuntimeError("append forbidden during indexed recovery")
        identity = self._cycle_id(cycle_id)
        if stage not in STAGES:
            raise EpisodeOrderError(f"unknown stage {stage}")
        if corrects:
            self._require_correction_target(identity, stage, corrects)
        else:
            expected = self._expected_stage(identity)
            if stage != expected:
                raise EpisodeOrderError(
                    f"{stage} cannot be appended; next stage is {expected}"
                )
        if stage in {"ACT", "RAW_POST"}:
            self._require_frozen_predict(identity)
        ready = _json_ready(body)
        cited = list(references or [])
        if stage in _AFTER_PREDICT:
            predict = self.frozen_predict(identity)
            if predict is not None:
                cited = _with_predict_refs(cited, predict)
        if corrects:
            token = f"corrects:{corrects}"
            if token not in cited:
                cited.append(token)
        digest, basis = _digest(ready, raw, source_ref)
        nonce = self._episode_nonce(identity)
        prev = self._prev_sha256(identity)
        record: dict[str, object] = {
            "record_id": "rec_" + uuid.uuid4().hex,
            "cycle_id": identity,
            "stage": stage,
            "episode_nonce": nonce,
            "prev_sha256": prev,
            "chain_sha256": chain_digest(prev, digest, nonce, stage),
            "producing_component": _nonempty(producing_component, "producing component"),
            "source": _nonempty(source, "source"),
            "source_time": _stamp(source_time),
            "capture_time": datetime.now(timezone.utc).isoformat(),
            "elapsed_ns": time.perf_counter_ns() - self._origin_ns,
            "clock_epoch": self.clock_epoch,
            "schema_version": SCHEMA_VERSION,
            "code_version": _code_version(),
            "status": status,
            "references": cited,
            "units": _nonempty(units, "units"),
            "sha256": digest,
            "sha256_basis": basis,
            "corrects": corrects,
            "body": ready,
        }
        self._commit(record)
        return dict(record)

    def _commit(self, record: dict[str, object]) -> None:
        self._ensure_epoch()
        cycle_id = str(record["cycle_id"])
        stage = str(record["stage"])
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        self._append_line(self._stage_path(cycle_id, stage), line)
        manifest = {
            "record_id": record["record_id"],
            "cycle_id": cycle_id,
            "stage": stage,
            "status": record["status"],
            "sha256": record["sha256"],
            "sha256_basis": record["sha256_basis"],
            "corrects": record["corrects"],
            "schema_version": record["schema_version"],
            "code_version": record["code_version"],
            "capture_time": record["capture_time"],
        }
        manifest_line = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        self._append_line(self.root / cycle_id / "manifest.jsonl", manifest_line)
        self._append_line(self.root / "manifest.jsonl", manifest_line)
        checkpoint = {
            "checkpoint_id": "chk_" + uuid.uuid4().hex,
            "cycle_id": cycle_id,
            "record_id": record["record_id"],
            "stage": stage,
            "sha256": record["sha256"],
            "status": record["status"],
            "corrects": record["corrects"],
            "capture_time": record["capture_time"],
            "schema_version": record["schema_version"],
            "code_version": record["code_version"],
        }
        self._append_line(
            self.root / "checkpoints.jsonl",
            json.dumps(checkpoint, sort_keys=True, separators=(",", ":")),
        )

    def _ensure_epoch(self) -> None:
        if self._epoch_written:
            return
        payload = {
            "clock_epoch": self.clock_epoch,
            "capture_time": datetime.now(timezone.utc).isoformat(),
            "note": "elapsed_ns is monotonic inside this process epoch only",
        }
        self._append_line(
            self.root / "clock_epochs.jsonl",
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
        )
        self._epoch_written = True

    def _episode_nonce(self, cycle_id: str) -> str:
        for record in self.committed_records(cycle_id):
            nonce = record.get("episode_nonce")
            if isinstance(nonce, str) and nonce.strip():
                return nonce
        return "epn_" + uuid.uuid4().hex

    def _prev_sha256(self, cycle_id: str) -> str:
        records = self.committed_records(cycle_id)
        if not records:
            return ""
        digest = records[-1].get("sha256")
        return digest if isinstance(digest, str) else ""

    def _expected_stage(self, cycle_id: str) -> str:
        present = [
            str(record["stage"])
            for record in self.committed_records(cycle_id)
            if not record.get("corrects")
        ]
        if not present:
            return "RAW_PRE"
        last = present[-1]
        index = STAGES.index(last)
        if index == len(STAGES) - 1:
            raise EpisodeOrderError("episode is complete; append a correction")
        return STAGES[index + 1]

    def _verify_outcome(self, cycle_id: str) -> str:
        outcome = None
        for record in self.committed_records(cycle_id):
            if record["stage"] == "VERIFY" and not record.get("corrects"):
                outcome = str(record["status"])
        if outcome not in VERIFY_OUTCOMES:
            raise EpisodeOrderError("VERIFY must be committed before LEARN")
        return outcome

    def _require_frozen_predict(self, cycle_id: str) -> dict[str, object]:
        predict = self.frozen_predict(cycle_id)
        if predict is None or not predict.get("sha256"):
            raise EpisodeOrderError("PREDICT must be frozen before ACT or RAW_POST")
        return predict

    def _require_correction_target(self, cycle_id: str, stage: str, corrects: str) -> None:
        target = self._find_record(cycle_id, corrects)
        if target is None:
            raise EpisodeOrderError("correction must cite an existing record")
        if target.get("stage") != stage or target.get("cycle_id") != cycle_id:
            raise EpisodeOrderError("correction must cite the same cycle and stage")

    def _find_record(self, cycle_id: str, record_id: str) -> dict[str, object] | None:
        for record in self.committed_records(cycle_id):
            if record.get("record_id") == record_id:
                return record
        return None

    def _record_from_checkpoint(self, row: Mapping[str, object]) -> dict[str, object]:
        cycle_id = str(row.get("cycle_id"))
        record_id = str(row.get("record_id"))
        found = self._find_record(cycle_id, record_id)
        if found is None:
            raise EpisodeOrderError(f"checkpoint {record_id} has no committed record")
        return found

    def _checkpoints(self) -> list[dict[str, object]]:
        return self._read_jsonl(self.root / "checkpoints.jsonl")

    def _stage_lines(self, cycle_id: str, stage: str) -> list[dict[str, object]]:
        return self._read_jsonl(self._stage_path(cycle_id, stage))

    def _stage_path(self, cycle_id: str, stage: str) -> Path:
        return self.root / cycle_id / f"{stage}.jsonl"

    def _cycle_id(self, cycle_id: str) -> str:
        identity = str(cycle_id).strip()
        if _CYCLE_ID.fullmatch(identity) is None:
            raise ValueError("cycle id must be a single path segment")
        return identity

    @staticmethod
    def _append_line(path: Path, line: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as handle:
            handle.write(line.encode("utf-8"))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, object]]:
        if not path.exists():
            return []
        rows: list[dict[str, object]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                rows.append(parsed)
        return rows


def chain_digest(
    prev_sha256: str,
    record_sha256: str,
    episode_nonce: str,
    stage: str,
) -> str:
    """Hash the link from the previous record to this one.

    The body digest stays independent. This chain only proves order, the
    episode nonce, and which stage the link belongs to.
    """

    return sha256(
        canonical_bytes(
            {
                "episode_nonce": episode_nonce,
                "prev_sha256": prev_sha256,
                "sha256": record_sha256,
                "stage": stage,
            }
        )
    ).hexdigest()


def _digest(body: object, raw: bytes | None, source_ref: str | None) -> tuple[str, str]:
    if raw is not None:
        return sha256(raw).hexdigest(), "raw_bytes"
    if source_ref:
        return sha256(source_ref.encode("utf-8")).hexdigest(), "source_ref"
    return sha256(canonical_bytes(body)).hexdigest(), "body"


def _with_predict_refs(references: list[str], predict: Mapping[str, object]) -> list[str]:
    cited = list(references)
    record_ref = f"predict:{predict.get('record_id')}"
    hash_ref = f"predict_sha256:{predict.get('sha256')}"
    if record_ref not in cited:
        cited.append(record_ref)
    if hash_ref not in cited:
        cited.append(hash_ref)
    return cited


def _checkpoint(row: Mapping[str, object]) -> Checkpoint:
    corrects = row.get("corrects")
    return Checkpoint(
        checkpoint_id=str(row.get("checkpoint_id")),
        cycle_id=str(row.get("cycle_id")),
        record_id=str(row.get("record_id")),
        stage=str(row.get("stage")),
        sha256=str(row.get("sha256")),
        status=str(row.get("status")),
        capture_time=str(row.get("capture_time")),
        corrects=None if corrects in (None, "") else str(corrects),
    )
