"""GARVIS automatic Hypercube Heartbeat kernel.

The phi relation is a HYPOTHESIS_UNDER_TEST. The identity
1/phi + 1/phi^2 = 1 is mathematical. Prediction witness capture is an
automatic non-blocking evidence operation, not a pause state.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Tuple

from .article_xix_math import ALPHA as ALPHA
from .article_xix_math import BETA as BETA
from .article_xix_math import PHI as PHI
from .article_xix_math import lattice_c, positive
from .episodes.filer import EpisodeFiler, _json_ready

if not math.isclose(ALPHA + BETA, 1.0, rel_tol=0.0, abs_tol=1e-15):
    raise RuntimeError("canonical phi identity failed")


def _now() -> float:
    return time.time()


def _canonical(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def _hash(payload: Mapping[str, Any]) -> str:
    return sha256(_canonical(payload).encode("utf-8")).hexdigest()


class ClaimStatus(str, Enum):
    SELF_CLAIM = "self_claim"
    VERIFIED = "verified"
    HYPOTHESIS = "hypothesis"
    CONTRADICTED = "contradicted"
    UNKNOWN = "unknown"


class CycleStatus(str, Enum):
    COMPLETED = "completed"
    QUEUED_PROTECTED_ACTION = "queued_protected_action"
    FAILED = "failed"


@dataclass(frozen=True)
class SelfClaim:
    statement: str
    status: ClaimStatus = ClaimStatus.SELF_CLAIM
    source: str = "GARVIS"
    timestamp: float = field(default_factory=_now)
    sha256: str = ""

    def sealed(self) -> "SelfClaim":
        digest = _hash(
            {
                "statement": self.statement,
                "status": self.status.value,
                "source": self.source,
                "timestamp": self.timestamp,
            }
        )
        return SelfClaim(
            statement=self.statement,
            status=self.status,
            source=self.source,
            timestamp=self.timestamp,
            sha256=digest,
        )


@dataclass
class OABState:
    cycle_id: str
    raw_pre: Any
    prediction: Mapping[str, Any]
    prediction_sha256: str
    proposal: Mapping[str, Any]
    plan: Mapping[str, Any]
    protected_action: bool
    artifact_sha256: str
    status: CycleStatus
    raw_post: Any = None
    diff: Any = None
    error: Any = None
    verification: Mapping[str, Any] = field(default_factory=dict)
    contradictions: List[Mapping[str, Any]] = field(default_factory=list)
    self_claims: List[SelfClaim] = field(default_factory=list)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    latency_ns: Mapping[str, int] = field(default_factory=dict)


class TailFilingError(RuntimeError):
    """Standalone tail filing failed after witness + learn succeeded.

    Carries the completed state and capture flags so the caller can
    resume filing from the last committed stage without repeating
    committed stages (see HeartbeatKernel.resume_remaining_stages).
    """

    def __init__(
        self,
        state: OABState,
        *,
        raw_post_captured: bool,
        diff_captured: bool,
    ) -> None:
        super().__init__(
            f"tail filing incomplete for cycle {state.cycle_id}; "
            "witness persisted, resume_remaining_stages can continue"
        )
        self.state = state
        self.raw_post_captured = raw_post_captured
        self.diff_captured = diff_captured


class PredictionWitnessLedger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS frozen_predictions(
                prediction_id TEXT PRIMARY KEY,
                cycle_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                frozen_at REAL NOT NULL
            )
            """
        )
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS results(
                result_id TEXT PRIMARY KEY,
                prediction_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                recorded_at REAL NOT NULL
            )
            """
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cycle_timings("
            "prediction_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, "
            "recorded_at REAL NOT NULL)"
        )
        self.db.commit()

    def record_timing(self, prediction_id: str, timing: Mapping[str, Any]) -> None:
        self.db.execute(
            "INSERT INTO cycle_timings VALUES(?,?,?)",
            (prediction_id, _canonical(timing), _now()),
        )
        self.db.commit()

    def capture(
        self,
        cycle_id: str,
        prediction: Mapping[str, Any],
    ) -> Tuple[str, str]:
        prediction_id = "pred_" + uuid.uuid4().hex
        payload = dict(prediction)
        digest = _hash(payload)
        self.db.execute(
            "INSERT INTO frozen_predictions VALUES(?,?,?,?,?)",
            (
                prediction_id,
                cycle_id,
                _canonical(payload),
                digest,
                _now(),
            ),
        )
        self.db.commit()
        return prediction_id, digest

    def append_result(
        self,
        prediction_id: str,
        result: Mapping[str, Any],
    ) -> str:
        exists = self.db.execute(
            "SELECT 1 FROM frozen_predictions WHERE prediction_id=?",
            (prediction_id,),
        ).fetchone()
        if exists is None:
            raise KeyError("prediction does not exist")
        result_id = "res_" + uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO results VALUES(?,?,?,?)",
            (
                result_id,
                prediction_id,
                _canonical(dict(result)),
                _now(),
            ),
        )
        self.db.commit()
        return result_id

    def close(self) -> None:
        self.db.close()


FrozenPredictionLedger = PredictionWitnessLedger


class SideEffectQueue:
    """Protected side effects queue without blocking later heartbeat cycles."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS side_effects(
                queue_id TEXT PRIMARY KEY,
                cycle_id TEXT NOT NULL,
                artifact_sha256 TEXT NOT NULL,
                action_json TEXT NOT NULL,
                state TEXT NOT NULL,
                queued_at REAL NOT NULL
            )
            """
        )
        self.db.commit()

    def enqueue(
        self,
        cycle_id: str,
        artifact_sha256: str,
        action: Mapping[str, Any],
    ) -> str:
        queue_id = "act_" + uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO side_effects VALUES(?,?,?,?,?,?)",
            (
                queue_id,
                cycle_id,
                artifact_sha256,
                _canonical(dict(action)),
                "pending_authorization",
                _now(),
            ),
        )
        self.db.commit()
        return queue_id

    def pending_count(self) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) FROM side_effects "
            "WHERE state='pending_authorization'"
        ).fetchone()
        return int(row[0])

    def close(self) -> None:
        self.db.close()


def phi_candidate(observer: float, actor: float, bridge: float) -> Optional[float]:
    """Positive-domain C via lattice_c.

    Zero, negative, and nonfinite inputs are undefined (None). This wrapper
    does not recompute the product and does not clamp.
    """
    try:
        return lattice_c(observer, actor, bridge)
    except (TypeError, ValueError, OverflowError):
        return None


def lambda_candidate(
    observer: float,
    actor: float,
    bridge: float,
    lam: float,
) -> float:
    # Comparison model uses the same strictly positive measurement domain as OAB.
    # It never supplies epsilon floors or silently coerces invalid inputs.
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not math.isfinite(lam):
        raise ValueError("lambda must be finite and within [0,1]")
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lambda must be in [0,1]")
    observer = positive(observer)
    actor = positive(actor)
    bridge = positive(bridge)
    o, oe = math.frexp(observer)
    a, ae = math.frexp(actor ** lam)
    b, be = math.frexp(bridge ** (1.0 - lam))
    try:
        return positive(math.ldexp(o * a * b, oe + ae + be))
    except OverflowError as exc:
        raise ValueError("comparison result exceeds the finite float range") from exc


def benchmark_phi(
    observer: float,
    actor: float,
    bridge: float,
    target: float,
) -> Mapping[str, Any]:
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target):
        raise ValueError("benchmark target must be finite")
    def residual(value: float) -> float:
        difference = abs(value - target)
        if not math.isfinite(difference):
            raise ValueError("benchmark residual exceeds the finite float range")
        return difference

    phi_value = phi_candidate(observer, actor, bridge)
    phi_error = None if phi_value is None else residual(phi_value)
    best = None
    if phi_value is not None and phi_error is not None:
        best = ("phi", ALPHA, phi_error, phi_value)
    comparisons = []
    for index in range(21):
        lam = index / 20.0
        value = lambda_candidate(observer, actor, bridge, lam)
        error = residual(value)
        comparisons.append(
            {
                "lambda": lam,
                "value": value,
                "absolute_error": error,
            }
        )
        if best is None or error < best[2]:
            best = ("lambda", lam, error, value)
    if best is None:
        raise RuntimeError("phi benchmark produced no comparison")
    return {
        "status": "HYPOTHESIS_UNDER_TEST",
        "phi": {
            "lambda_equivalent": ALPHA,
            "value": phi_value,
            "absolute_error": phi_error,
        },
        "comparisons": comparisons,
        "winner": {
            "family": best[0],
            "lambda": best[1],
            "absolute_error": best[2],
            "value": best[3],
        },
    }


class HeartbeatKernel:
    def __init__(
        self,
        prediction_ledger: PredictionWitnessLedger,
        side_effect_queue: SideEffectQueue,
        episode_filer: Optional[EpisodeFiler] = None,
        file_remaining_stages: bool = False,
    ) -> None:
        self.prediction_ledger = prediction_ledger
        self.side_effect_queue = side_effect_queue
        self.episode_filer = episode_filer
        # Ownership of stages RAW_POST..LEARN: the heartbeat service files
        # them (it owns RSI assessment/advance). A standalone kernel caller
        # may opt in here; LEARN is then filed held, never advanced, because
        # the kernel has no previous RSI or coherence measurement.
        self.file_remaining_stages = file_remaining_stages

    @staticmethod
    def self_claim(statement: str) -> SelfClaim:
        clean = statement.strip()
        if not clean:
            raise ValueError("self claim must not be empty")
        return SelfClaim(clean).sealed()

    @staticmethod
    def _artifact_identity(
        cycle_id: str,
        prediction_sha256: str,
        proposal: Mapping[str, Any],
        plan: Mapping[str, Any],
        protected_action: bool,
    ) -> str:
        return _hash(
            {
                "cycle_id": cycle_id,
                "prediction_sha256": prediction_sha256,
                "proposal": dict(proposal),
                "plan": dict(plan),
                "protected_action": protected_action,
            }
        )

    def run_cycle(
        self,
        observe: Callable[[], Any],
        predict: Callable[[Any], Mapping[str, Any]],
        propose: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]],
        plan: Callable[
            [Any, Mapping[str, Any], Mapping[str, Any]],
            Mapping[str, Any],
        ],
        is_protected: Callable[[Mapping[str, Any]], bool],
        execute_internal: Callable[[Mapping[str, Any]], Any],
        verify: Callable[
            [Any, Any, Mapping[str, Any]],
            Mapping[str, Any],
        ],
        diff: Callable[[Any, Any], Any],
        learn: Callable[[OABState], None],
        self_claims: Tuple[str, ...] = (),
        provenance: Optional[Mapping[str, Any]] = None,
    ) -> OABState:
        cycle_id = "hb_" + uuid.uuid4().hex
        started = time.perf_counter_ns()
        stage = started
        timing: dict[str, int] = {}

        def mark(name: str) -> None:
            nonlocal stage
            now = time.perf_counter_ns()
            timing[name] = now - stage
            stage = now

        raw_pre = deepcopy(observe())
        self._file_raw_pre(cycle_id, raw_pre)
        mark("RAW_PRE")
        prediction = deepcopy(dict(predict(deepcopy(raw_pre))))

        # Automatic witness capture; no manual approval or pause.
        # The episode PREDICT line is frozen in the same window, before ACT.
        prediction_id, prediction_sha = self.prediction_ledger.capture(
            cycle_id,
            prediction,
        )
        self._file_predict(cycle_id, prediction, prediction_sha, prediction_id)

        proposal = deepcopy(dict(propose(deepcopy(raw_pre), deepcopy(prediction))))
        plan_payload = deepcopy(dict(plan(
            deepcopy(raw_pre), deepcopy(prediction), deepcopy(proposal)
        )))
        protected = bool(is_protected(deepcopy(proposal)))
        artifact_sha = self._artifact_identity(
            cycle_id,
            prediction_sha,
            proposal,
            plan_payload,
            protected,
        )
        claims = [self.self_claim(item) for item in self_claims]

        authority = str((provenance or {}).get("creator") or "unavailable")
        mark("PREDICT")
        raw_post_captured = False
        diff_captured = False
        if protected:
            queue_id = self.side_effect_queue.enqueue(
                cycle_id,
                artifact_sha,
                proposal,
            )
            self._file_act(
                cycle_id,
                receipt=queue_id,
                kind="queued_protected",
                protected=True,
                artifact_sha=artifact_sha,
                authority=authority,
                source_time=self._source_time(raw_pre),
            )
            mark("QUEUE")
            state = OABState(
                cycle_id=cycle_id,
                raw_pre=raw_pre,
                prediction=prediction,
                prediction_sha256=prediction_sha,
                proposal=proposal,
                plan=plan_payload,
                protected_action=True,
                artifact_sha256=artifact_sha,
                status=CycleStatus.QUEUED_PROTECTED_ACTION,
                verification={
                    "prediction_id": prediction_id,
                    "queue_id": queue_id,
                    "heartbeat_continues": True,
                },
                self_claims=claims,
                provenance=dict(provenance or {}),
            )
        else:
            self._file_act(
                cycle_id,
                receipt=artifact_sha,
                kind="internal",
                protected=False,
                artifact_sha=artifact_sha,
                authority=authority,
                source_time=self._source_time(raw_pre),
            )
            raw_post = None
            observed_diff = None
            verification: dict[str, Any] = {}
            contradictions: list[Any] = []
            try:
                observed = execute_internal(deepcopy(proposal))
                mark("ACT")
                raw_post = deepcopy(observed)
                raw_post_captured = True
                mark("RAW_POST_CAPTURE")
                observed_diff = diff(deepcopy(prediction), deepcopy(raw_post))
                diff_captured = True
                mark("DIFF")
                verification = dict(
                    verify(deepcopy(raw_pre), deepcopy(raw_post), deepcopy(prediction))
                )
                mark("VERIFY")
                contradictions = list(
                    verification.get("contradictions", [])
                )
                state = OABState(
                    cycle_id=cycle_id,
                    raw_pre=raw_pre,
                    prediction=prediction,
                    prediction_sha256=prediction_sha,
                    proposal=proposal,
                    plan=plan_payload,
                    protected_action=False,
                    artifact_sha256=artifact_sha,
                    status=CycleStatus.COMPLETED,
                    raw_post=raw_post,
                    diff=observed_diff,
                    verification=verification,
                    contradictions=contradictions,
                    self_claims=claims,
                    provenance=dict(provenance or {}),
                )
            except Exception as exc:
                mark("FAILED_STAGE")
                state = OABState(
                    cycle_id=cycle_id,
                    raw_pre=raw_pre,
                    prediction=prediction,
                    prediction_sha256=prediction_sha,
                    proposal=proposal,
                    plan=plan_payload,
                    protected_action=False,
                    artifact_sha256=artifact_sha,
                    status=CycleStatus.FAILED,
                    raw_post=raw_post,
                    diff=observed_diff,
                    verification=verification,
                    contradictions=contradictions,
                    error={"type": type(exc).__name__},
                    self_claims=claims,
                    provenance=dict(provenance or {}),
                )

        state.latency_ns = dict(timing)
        self.prediction_ledger.append_result(
            prediction_id,
            {
                "status": state.status.value,
                "artifact_sha256": artifact_sha,
                "verification": dict(state.verification),
                "contradictions": list(state.contradictions),
                "error": state.error,
                **(
                    {
                        "raw_post": _json_ready(deepcopy(state.raw_post)),
                        "raw_post_captured": raw_post_captured,
                        "diff": _json_ready(deepcopy(state.diff)),
                        "diff_captured": diff_captured,
                    }
                    if self.file_remaining_stages and not protected
                    else {}
                ),
                "latency_ns": dict(timing),
            },
        )
        mark("RESULT_PERSIST")
        callback_status = "returned"
        try:
            learn(state)
        except BaseException:
            callback_status = "raised"
            raise
        finally:
            mark("LEARN_CALLBACK")
            timing["TOTAL"] = time.perf_counter_ns() - started
            state.latency_ns = dict(timing)
            self.prediction_ledger.record_timing(
                prediction_id,
                {"latency_ns": dict(timing), "callback_status": callback_status},
            )
        # Standalone tail filing runs last: the witness result is already
        # persisted and learn(state) has succeeded, so a tail failure
        # leaves an incomplete, recoverable episode rather than losing
        # the witness or closing LEARN before learning finished.
        if self.file_remaining_stages and not protected:
            try:
                self._file_remaining_stages(
                    state,
                    raw_post_captured=raw_post_captured,
                    diff_captured=diff_captured,
                )
            except Exception as exc:
                raise TailFilingError(
                    state,
                    raw_post_captured=raw_post_captured,
                    diff_captured=diff_captured,
                ) from exc
        return state

    def resume_remaining_stages(self, error: TailFilingError) -> OABState:
        """Resume standalone tail filing from the last committed stage."""
        self._file_remaining_stages(
            error.state,
            raw_post_captured=error.raw_post_captured,
            diff_captured=error.diff_captured,
        )
        return error.state

    @staticmethod
    def _source_time(raw_pre: Any) -> str:
        if isinstance(raw_pre, Mapping):
            stamp = raw_pre.get("observed_at")
            if stamp is not None and str(stamp).strip():
                return str(stamp)
        return "unavailable"

    def _file_raw_pre(self, cycle_id: str, raw_pre: Any) -> None:
        filer = self.episode_filer
        if filer is None:
            return
        filer.append_raw_pre(
            cycle_id,
            body=raw_pre,
            producing_component="garvis.heartbeat_kernel",
            source="heartbeat.observe",
            source_time=self._source_time(raw_pre),
            units="unavailable",
        )

    def _file_predict(
        self,
        cycle_id: str,
        prediction: Mapping[str, Any],
        prediction_sha: str,
        prediction_id: str,
    ) -> None:
        filer = self.episode_filer
        if filer is None:
            return
        filer.append_predict(
            cycle_id,
            body=dict(prediction),
            producing_component="garvis.heartbeat_kernel",
            source="heartbeat.predict",
            source_time="unavailable",
            units="unavailable",
            references=[
                f"ledger_prediction:{prediction_id}",
                f"ledger_sha256:{prediction_sha}",
            ],
        )

    def _file_act(
        self,
        cycle_id: str,
        *,
        receipt: str,
        kind: str,
        protected: bool,
        artifact_sha: str,
        authority: str,
        source_time: str,
    ) -> None:
        filer = self.episode_filer
        if filer is None:
            return
        filer.append_act(
            cycle_id,
            body={
                "receipt": receipt,
                "kind": kind,
                "protected": protected,
                "authority": authority,
                "artifact_sha256": artifact_sha,
            },
            producing_component="garvis.heartbeat_kernel",
            source="heartbeat.act",
            source_time=source_time,
            units="unavailable",
        )

    def _file_remaining_stages(
        self,
        state: OABState,
        *,
        raw_post_captured: bool,
        diff_captured: bool,
    ) -> None:
        """File RAW_POST, DIFF, VERIFY, LEARN for a standalone cycle.

        Protected cycles never reach here: the action has not run, so the
        episode correctly remains at ACT awaiting authorization. LEARN is
        held (previous RSI and coherence are UNKNOWN to the kernel), and
        VERIFY is AMBIGUOUS unless the cycle failed or contradicted its
        prediction; the kernel does not claim verified RSI advance.
        """
        filer = self.episode_filer
        if filer is None:
            return
        committed = {str(r["stage"]) for r in filer.replay(state.cycle_id)}
        common = {
            "producing_component": "garvis.heartbeat_kernel",
            "source_time": self._source_time(state.raw_pre),
            "units": "unavailable",
        }
        post = state.raw_post if raw_post_captured else {"error": state.error}
        if "RAW_POST" not in committed:
            filer.append_raw_post(
                state.cycle_id, body=post, source="heartbeat.raw_post", **common
            )
        if "DIFF" not in committed:
            filer.append_diff(
                state.cycle_id,
                body=state.diff if diff_captured else {"unavailable": True},
                source="heartbeat.diff",
                **common,
            )
        failed = state.status is CycleStatus.FAILED or bool(state.contradictions)
        outcome = "FAILED" if failed else "AMBIGUOUS"
        if "VERIFY" not in committed:
            filer.append_verify(
                state.cycle_id,
                outcome=outcome,
                body={
                    "outcome": outcome,
                    "verification": dict(state.verification),
                    "contradictions": list(state.contradictions),
                },
                source="heartbeat.verify",
                **common,
            )
        if "LEARN" not in committed:
            filer.append_learn(
                state.cycle_id,
                previous=None,
                coherence=None,
                claim=None,
                memory_ref=f"heartbeat_kernel#{state.cycle_id}",
                hold_reason=(
                    "standalone kernel filing; previous RSI and coherence "
                    "UNKNOWN, RSI held"
                ),
                source="heartbeat.learn",
                **common,
            )
