"""GARVIS Double-Slit Brain Adapter for CI Agents

This module adapts the Genesis X double-slit falsification harness for use
by all GARVIS CI bots. Every bot decision is framed as an OAB observation:

  A                  = predicted outcome amplitude (what the bot expected)
  B                  = observed outcome amplitude (what actually happened)
  O                  = confidence / overlap factor [0, 1]
  delta_theta        = phase difference (contextual offset of the decision)
  measured_intensity = the actual CI result

If A ≈ B, the bot's model is symmetric (good prediction).
If A ≠ B, the bot's model is discriminating-asymmetric (prediction error → falsify).

The brain enforces:
  - Self-falsification loops for all diagnostic operations
  - Epistemic boundaries: NOT_ESTABLISHED for AGI, consciousness, new physics
  - Zero LLM / canned responses — this is pure numerical falsification

Usage in a CI bot:

    from garvis_brain_adapter import BrainAdapter, EpistemicBoundary

    brain = BrainAdapter(agent_name="ci-fix-bot")

    # Record a prediction
    brain.predict(
        label="fix-bash-quote-mangling",
        predicted=1.0,        # bot expected success (amplitude 1.0)
        confidence=0.9,       # 90% confident
    )

    # After CI runs, observe the actual result
    result = brain.observe(
        label="fix-bash-quote-mangling",
        observed=0.0,         # the fix didn't work (amplitude 0.0)
        phase=0.0,            # no contextual offset
    )

    # Score and falsify
    score = brain.score()
    print(brain.falsify())

All bots share a persistent brain ledger at .garvis/brain-ledger.json so
patterns accumulate across runs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- Genesis X brain import ---
# Try multiple resolution paths so this works from any workflow context
_BRAIN_PATHS = [
    Path(__file__).resolve().parent.parent / "genesis-x",
    Path(__file__).resolve().parent.parent.parent / "genesis-x",
    Path.cwd() / "genesis-x",
    Path.cwd() / "procityhub" / "genesis-x",
]

_brain_imported = False
for _p in _BRAIN_PATHS:
    if (_p / "brain.py").exists():
        sys.path.insert(0, str(_p))
        _brain_imported = True
        break

if _brain_imported:
    from brain import (  # type: ignore[import-not-found]
        ALPHA,
        BETA,
        PHI,
        DiscriminationClass,
        DoubleSlitBrain,
        DoubleSlitObservation,
        EmpiricalStatus,
        EpistemicBoundary as BrainEpistemicBoundary,  # type: ignore[import-not-found]
        classify_path_pair,
        phi_visibility,
        qm_visibility,
        self_test,
    )
else:
    # Fallback if brain.py is not available — define minimal stubs
    PHI = (1.0 + math.sqrt(5.0)) / 2.0
    ALPHA = 1.0 / PHI
    BETA = 1.0 / (PHI * PHI)

    class DiscriminationClass:  # type: ignore[no-redef]
        NON_DISCRIMINATING_SYMMETRIC = "NON_DISCRIMINATING_SYMMETRIC"
        DISCRIMINATING_ASYMMETRIC = "DISCRIMINATING_ASYMMETRIC"

    class EmpiricalStatus:  # type: ignore[no-redef]
        NOT_EVALUATED = "NOT_EVALUATED"
        DIRECTIONAL_SUPPORT_QM = "DIRECTIONAL_SUPPORT_QM"
        DIRECTIONAL_SUPPORT_PHI = "DIRECTIONAL_SUPPORT_PHI"
        INDETERMINATE = "INDETERMINATE"

    def classify_path_pair(A: float, B: float, *, relative_tolerance: float = 1e-9) -> str:
        scale = max(abs(A), abs(B), 1.0)
        if abs(A - B) <= relative_tolerance * scale:
            return DiscriminationClass.NON_DISCRIMINATING_SYMMETRIC
        return DiscriminationClass.DISCRIMINATING_ASYMMETRIC

    def qm_visibility(A: float, B: float, O: float = 1.0) -> float:
        return (2.0 * O * math.sqrt(A * B)) / (A + B) if (A + B) > 0 else 0.0

    def phi_visibility(A: float, B: float, O: float = 1.0) -> float:
        if A <= 0 or B <= 0:
            return 0.0
        t1 = (A ** ALPHA) * (B ** BETA)
        t2 = (A ** BETA) * (B ** ALPHA)
        return O * (t1 + t2) / (A + B)

    def self_test() -> dict:
        return {"SELF_TEST": "SKIPPED", "reason": "brain.py not available"}

    class DoubleSlitBrain:  # type: ignore[no-redef]
        pass

    class DoubleSlitObservation:  # type: ignore[no-redef]
        def __init__(self, A, B, O, delta_theta, measured_intensity, label=""):
            self.A = A
            self.B = B
            self.O = O
            self.delta_theta = delta_theta
            self.measured_intensity = measured_intensity
            self.label = label

    class BrainEpistemicBoundary:  # type: ignore[no-redef]
        @staticmethod
        def asdict() -> dict:
            return {
                "canonical_lattice_law": "HYPOTHESIS_UNDER_TEST",
                "interference_discriminator": "HYPOTHESIS_UNDER_TEST",
                "discriminator_empirical_status": "NOT_EVALUATED",
                "agi": "NOT_ESTABLISHED",
                "consciousness": "NOT_ESTABLISHED",
                "new_physics": "NOT_ESTABLISHED",
            }


@dataclass(frozen=True)
class AgentPrediction:
    """A bot's prediction before CI runs."""
    label: str
    predicted: float        # A: predicted outcome amplitude [0, 1]
    confidence: float       # O: confidence factor [0, 1]
    agent_name: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentObservation:
    """What actually happened after CI ran."""
    label: str
    observed: float         # B: observed outcome amplitude [0, 1]
    phase: float            # delta_theta: contextual offset
    timestamp: float = field(default_factory=time.time)


@dataclass
class FalsificationResult:
    """Result of the double-slit falsification gate."""
    label: str
    agent_name: str
    path_class: str
    qm_residual: float
    phi_residual: float
    qm_visibility: float
    phi_visibility: float
    verdict: str            # "CONFIRMED" | "FALSIFIED" | "INDETERMINATE"
    epistemic_boundary: dict[str, str]
    falsified: bool = False


class BrainAdapter:
    """Double-slit brain adapter for CI agents.

    Wraps the Genesis X brain so every bot decision goes through:
    1. predict() — record what the bot expects
    2. observe() — record what actually happened
    3. score() — compute residuals
    4. falsify() — accept or reject the bot's model

    The ledger persists across runs at .garvis/brain-ledger.json.
    """

    LEDGER_PATH = Path(".garvis/brain-ledger.json")

    def __init__(self, agent_name: str, repo_path: str | Path = "."):
        self.agent_name = agent_name
        self.repo_path = Path(repo_path)
        self.predictions: dict[str, AgentPrediction] = {}
        self.observations: list[AgentObservation] = []
        self.results: list[FalsificationResult] = []
        self._commit_uncertain = False
        self._ledger = self._load_ledger()

    @contextmanager
    def _ledger_transaction(self, *, reconcile=False):
        """Serialize cooperating ledger transactions."""
        import fcntl

        lock_path = (
            self.repo_path / self.LEDGER_PATH
        ).with_suffix(".lock")

        lock_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        fd = os.open(
            lock_path,
            os.O_CREAT | os.O_RDWR,
            0o600,
        )

        with os.fdopen(fd, "rb+") as lock:
            deadline = time.monotonic() + 5.0

            while True:
                try:
                    fcntl.flock(
                        lock.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB,
                    )
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "Evidence transaction lock timeout"
                        )
                    time.sleep(0.01)

            if not reconcile and (
                self._commit_uncertain
                or os.path.lexists(self._intent_path())
            ):
                raise RuntimeError(
                    "Evidence commit uncertain; "
                    "reconciliation required"
                )

            self._ledger = self._load_ledger()
            baseline = copy.deepcopy(self._ledger)

            try:
                yield
            except BaseException:
                self._ledger = baseline
                raise

    def recover_pending(self) -> str:
        """Reconcile only an exact local before/after image under the writer lock.

        This is crash recovery, not authentication of a ledger or permission to
        learn. Unknown states remain blocked and their evidence is preserved.
        """
        with self._ledger_transaction(reconcile=True):
            intent_path = self._intent_path()
            if not intent_path.exists():
                if self._commit_uncertain:
                    raise RuntimeError("Missing intent; reconciliation required")
                return "NO_PENDING_TRANSACTION"
            try:
                raw = intent_path.read_bytes()
                intent = json.loads(raw, object_pairs_hook=self._unique_json,
                                    parse_constant=self._reject_constant)
                if not isinstance(intent, dict) or set(intent) != {
                    "state", "previous_sha256", "candidate_sha256", "agent", "timestamp"
                }:
                    raise ValueError("invalid intent fields")
                def digest(value):
                    return (isinstance(value, str) and len(value) == 64
                            and all(c in "0123456789abcdef" for c in value))
                if (intent["state"] != "UNRESOLVED"
                        or not digest(intent["candidate_sha256"])
                        or not (intent["previous_sha256"] is None
                                or digest(intent["previous_sha256"]))
                        or not isinstance(intent["agent"], str)
                        or not intent["agent"]
                        or type(intent["timestamp"]) not in (int, float)
                        or not math.isfinite(intent["timestamp"])
                        or intent["timestamp"] <= 0):
                    raise ValueError("invalid intent")
                ledger_path = self.repo_path / self.LEDGER_PATH
                current = self._file_digest(ledger_path)
                if current == intent["candidate_sha256"]:
                    outcome = "COMMITTED"
                elif current == intent["previous_sha256"]:
                    outcome = "NOT_COMMITTED"
                else:
                    raise ValueError("neither recorded image matches")
                self._sync_ledger_directory(ledger_path)
                archive = intent_path.with_name(
                    "brain-recovery-" + hashlib.sha256(raw).hexdigest() + ".json"
                )
                archived = json.dumps({"intent": intent, "outcome": outcome},
                                      sort_keys=True, allow_nan=False).encode()
                if archive.exists():
                    if archive.read_bytes() != archived:
                        raise ValueError("recovery archive mismatch")
                else:
                    with archive.open("xb") as stream:
                        stream.write(archived)
                        stream.flush()
                        os.fsync(stream.fileno())
                self._sync_ledger_directory(ledger_path)
                self._clear_intent(ledger_path)
                self._commit_uncertain = False
                return outcome
            except (ValueError, OSError) as exc:
                raise RuntimeError("Evidence reconciliation required; original preserved") from exc

    def _load_ledger(self) -> dict[str, Any]:
        ledger_path = self.repo_path / self.LEDGER_PATH
        if ledger_path.exists():
            try:
                with open(ledger_path) as f:
                    data = json.load(
                        f,
                        object_pairs_hook=self._unique_json,
                        parse_constant=self._reject_constant,
                        parse_float=self._finite_float,
                    )
                self._validate_ledger(data)
                return data
            except (ValueError, OSError) as exc:
                raise RuntimeError(
                    "Evidence ledger unreadable; original preserved"
                ) from exc
        return {
            "agents": {},
            "total_observations": 0,
            "total_falsified": 0,
            "epistemic_boundary": self._epistemic_boundary(),
        }

    @staticmethod
    def _unique_json(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    @staticmethod
    def _reject_constant(value):
        raise ValueError("Non-finite JSON constant")

    @staticmethod
    def _finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Non-finite JSON number")
        return result

    @staticmethod
    def _validate_ledger(data):
        """Reject incomplete or internally contradictory committed evidence."""
        def require(condition):
            if not condition:
                raise RuntimeError("Malformed evidence ledger; original preserved")

        def count(value):
            return type(value) is int and value >= 0

        def finite(value):
            return type(value) in (int, float) and math.isfinite(value)

        def unit(value):
            return finite(value) and 0.0 <= value <= 1.0

        def stamp(value):
            return finite(value) and value > 0

        require(isinstance(data, dict))
        require(isinstance(data.get("agents"), dict))
        require(count(data.get("total_observations")))
        require(count(data.get("total_falsified")))
        require(isinstance(data.get("epistemic_boundary"), dict))
        total = falsified = 0

        for name, record in data["agents"].items():
            require(isinstance(name, str) and bool(name))
            require(isinstance(record, dict))
            observations = record.get("observations")
            pending = record.get("pending_predictions", {})
            require(isinstance(observations, list))
            require(isinstance(pending, dict))
            for key in ("total", "confirmed", "falsified", "indeterminate"):
                require(count(record.get(key)))
            labels = set()
            local_counts = {"CONFIRMED": 0, "FALSIFIED": 0, "INDETERMINATE": 0}
            for observation in observations:
                require(isinstance(observation, dict))
                label = observation.get("label")
                require(isinstance(label, str) and bool(label) and label not in labels)
                labels.add(label)
                prediction = observation.get("frozen_prediction")
                measured = observation.get("raw_observation")
                if prediction is None and measured is None:
                    # Legacy ledger entries contain outcomes but not their
                    # frozen pre-action predictions. Preserve them as historical
                    # data only; never promote them to verified learning.
                    require(set(observation) == {
                        "label", "verdict", "path_class",
                        "qm_residual", "phi_residual",
                        "qm_visibility", "phi_visibility", "timestamp",
                    })
                    require(stamp(observation.get("timestamp")))
                    require(isinstance(observation.get("path_class"), str))
                    require(all(finite(observation.get(k)) for k in (
                        "qm_residual", "phi_residual",
                        "qm_visibility", "phi_visibility",
                    )))
                    verdict = observation.get("verdict")
                    require(verdict in local_counts)
                    local_counts[verdict] += 1
                    continue
                require(isinstance(prediction, dict) and isinstance(measured, dict))
                require(unit(prediction.get("predicted")))
                require(unit(prediction.get("confidence")))
                require(stamp(prediction.get("timestamp")))
                require(unit(measured.get("observed")))
                require(finite(measured.get("phase")))
                require(stamp(measured.get("timestamp")))
                require(stamp(observation.get("timestamp")))
                require(prediction["timestamp"] <= measured["timestamp"])
                require(measured["timestamp"] <= observation["timestamp"])
                require(finite(observation.get("prediction_error")))
                require(math.isclose(
                    observation["prediction_error"],
                    measured["observed"] - prediction["predicted"],
                    rel_tol=1e-10, abs_tol=1e-10,
                ))
                require(all(finite(observation.get(k)) for k in
                    ("qm_residual", "phi_residual", "qm_visibility", "phi_visibility")))
                require(isinstance(observation.get("path_class"), str))
                verdict = observation.get("verdict")
                require(verdict in local_counts)
                error = abs(measured["observed"] - prediction["predicted"])
                expected_verdict = ("CONFIRMED" if error <= 0.15 else
                                    "FALSIFIED" if error > 0.5 else "INDETERMINATE")
                require(verdict == expected_verdict)
                expected_path = classify_path_pair(prediction["predicted"], measured["observed"])
                expected_path = expected_path if isinstance(expected_path, str) else expected_path.value
                require(observation["path_class"] == expected_path)
                require(math.isclose(observation["phi_residual"],
                                     measured["observed"] - prediction["predicted"],
                                     rel_tol=1e-10, abs_tol=1e-10))
                a, b, o = prediction["predicted"], measured["observed"], prediction["confidence"]
                for key, expected in (
                    ("qm_visibility", qm_visibility(a, b, o) if a + b > 0 else 0.0),
                    ("phi_visibility", phi_visibility(a, b, o) if a + b > 0 else 0.0),
                ):
                    require(math.isclose(observation[key], expected,
                                         rel_tol=1e-10, abs_tol=1e-10))
                local_counts[verdict] += 1
            for label, prediction in pending.items():
                require(isinstance(label, str) and bool(label) and label not in labels)
                require(isinstance(prediction, dict))
                require(unit(prediction.get("predicted")))
                require(unit(prediction.get("confidence")))
                require(stamp(prediction.get("timestamp")))
            require(record["total"] == len(observations))
            require(record["confirmed"] == local_counts["CONFIRMED"])
            require(record["falsified"] == local_counts["FALSIFIED"])
            require(record["indeterminate"] == local_counts["INDETERMINATE"])
            total += record["total"]
            falsified += record["falsified"]
        require(data["total_observations"] == total)
        require(data["total_falsified"] == falsified)

    def _intent_path(self):
        return (
            self.repo_path / self.LEDGER_PATH
        ).with_suffix(".pending")

    @staticmethod
    def _file_digest(path):
        try:
            return hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        except FileNotFoundError:
            return None

    def _sync_ledger_directory(self, ledger_path):
        fd = os.open(
            ledger_path.parent, os.O_RDONLY
        )
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _persist_intent(self, ledger_path, before, candidate):
        intent = self._intent_path()

        fd = os.open(
            intent,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )

        with os.fdopen(fd, "w") as stream:
            json.dump({
                "state": "UNRESOLVED",
                "previous_sha256": before,
                "candidate_sha256": candidate,
                "agent": self.agent_name,
                "timestamp": time.time(),
            }, stream, allow_nan=False)

            stream.flush()
            os.fsync(stream.fileno())

        self._sync_ledger_directory(ledger_path)

    def _clear_intent(self, ledger_path):
        self._intent_path().unlink()
        self._sync_ledger_directory(ledger_path)

    def _save_ledger(self) -> None:
        self._validate_ledger(self._ledger)

        ledger_path = self.repo_path / self.LEDGER_PATH
        ledger_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        before = self._file_digest(ledger_path)

        fd, temporary = tempfile.mkstemp(
            prefix=".brain-ledger-",
            dir=ledger_path.parent,
        )

        try:
            with os.fdopen(fd, "w") as f:
                json.dump(
                    self._ledger,
                    f,
                    indent=2,
                    allow_nan=False,
                )
                f.flush()
                os.fsync(f.fileno())

            candidate = self._file_digest(Path(temporary))

            self._commit_uncertain = True

            self._persist_intent(
                ledger_path, before, candidate
            )

            try:
                os.replace(temporary, ledger_path)
            except OSError:
                if self._file_digest(ledger_path) == before:
                    self._clear_intent(ledger_path)
                    self._commit_uncertain = False
                raise

            try:
                self._sync_ledger_directory(ledger_path)

                if self._file_digest(ledger_path) != candidate:
                    raise RuntimeError(
                        "Committed evidence digest mismatch"
                    )

                self._clear_intent(ledger_path)

            except OSError as exc:
                raise RuntimeError(
                    "Evidence durability uncertain; "
                    "reconciliation required"
                ) from exc

            self._commit_uncertain = False

        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _epistemic_boundary(self) -> dict[str, str]:
        return {
            "canonical_lattice_law": "HYPOTHESIS_UNDER_TEST",
            "interference_discriminator": "HYPOTHESIS_UNDER_TEST",
            "discriminator_empirical_status": "NOT_EVALUATED",
            "agi": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "new_physics": "NOT_ESTABLISHED",
            "value_authority": "HUMAN_CREATOR_LAW",
            "theology_status": "VALUE_GUIDANCE_NOT_PHYSICAL_PROOF",
            "note": "Mathematical consistency and software PASS do not establish physical truth. Faith and identity may guide values and approval; they are not treated as laboratory evidence.",
        }


    def _agent_record(self) -> dict[str, Any]:
        agent_key = self.agent_name
        if agent_key not in self._ledger["agents"]:
            self._ledger["agents"][agent_key] = {
                "observations": [],
                "pending_predictions": {},
                "total": 0,
                "confirmed": 0,
                "falsified": 0,
                "indeterminate": 0,
            }
        record = self._ledger["agents"][agent_key]
        record.setdefault("pending_predictions", {})
        return record

    def _store_pending_prediction(self, pred: "AgentPrediction") -> None:
        """Freeze prediction to disk before measurement. Memory is not authority."""
        record = self._agent_record()
        record["pending_predictions"][pred.label] = {
            "predicted": pred.predicted,
            "confidence": pred.confidence,
            "timestamp": pred.timestamp,
        }
        self._save_ledger()

    def _consume_pending_prediction(self, label: str) -> "AgentPrediction | None":
        record = self._agent_record()
        pending = record.get("pending_predictions", {}).get(label)
        if pending is None:
            return None
        return AgentPrediction(
            label=label,
            predicted=float(pending["predicted"]),
            confidence=float(pending["confidence"]),
            agent_name=self.agent_name,
            timestamp=float(pending["timestamp"]),
        )

    def predict(self, label: str, predicted: float, confidence: float) -> AgentPrediction:
        """Persist a frozen prediction before action."""
        with self._ledger_transaction():
            return self._predict_locked(
                label, predicted, confidence
            )

    def _predict_locked(self, label: str, predicted: float, confidence: float) -> AgentPrediction:
        for name, value in (
            ("predicted", predicted),
            ("confidence", confidence),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"Invalid measurement: {name}")

        if not isinstance(label, str) or not label:
            raise ValueError("Invalid prediction label")
        record = self._agent_record()
        if label in record["pending_predictions"]:
            raise ValueError("Frozen prediction already exists")

        if any(
            item["label"] == label
            for item in record["observations"]
        ):
            raise ValueError("Prediction label already completed")

        pred = AgentPrediction(
            label=label,
            predicted=predicted,
            confidence=confidence,
            agent_name=self.agent_name,
        )
        self._store_pending_prediction(pred)
        self.predictions[label] = pred
        return pred

    def observe(
        self,
        label: str,
        observed: float,
        phase: float = 0.0,
    ) -> FalsificationResult:
        """Record observation using committed evidence."""
        with self._ledger_transaction():
            return self._observe_locked(
                label, observed, phase
            )

    def _observe_locked(
        self,
        label: str,
        observed: float,
        phase: float,
    ) -> FalsificationResult:
        if (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isfinite(observed)
            or not 0.0 <= observed <= 1.0
        ):
            raise ValueError("Invalid observation")

        if (
            isinstance(phase, bool)
            or not isinstance(phase, (int, float))
            or not math.isfinite(phase)
        ):
            raise ValueError("Invalid observation phase")
        if not isinstance(label, str) or not label:
            raise ValueError("Invalid observation label")

        record = self._agent_record()

        if any(
            item["label"] == label
            for item in record["observations"]
        ):
            raise ValueError(
                "Observation label already completed"
            )

        pred = self._consume_pending_prediction(label)

        if pred is None:
            raise ValueError(
                "NO_RESONANT_ESTIMATE: frozen prediction unavailable"
            )
        else:
            A = pred.predicted
            O = pred.confidence

        B = observed
        delta_theta = phase

        # Classify the path pair
        path_class = classify_path_pair(A, B)

        # Compute visibilities (the brain's core discriminators)
        v_qm = qm_visibility(A, B, O) if (A + B) > 0 else 0.0
        v_phi = phi_visibility(A, B, O) if (A + B) > 0 else 0.0

        # Compute residuals — how far off was the prediction?
        # Using the double-slit intensity model:
        # I = A + B + 2*O*sqrt(A*B)*cos(delta_theta)  (QM)
        # I = A + B + 2*O*G_phi(A,B)*cos(delta_theta)  (Phi)
        cos_d = math.cos(delta_theta)

        if _brain_imported:
            from brain import predicted_intensity_qm  # type: ignore[import-not-found]
            _i_qm = predicted_intensity_qm(A, B, O, delta_theta)
            # Use QM intensity as the "predicted" and observed as "measured"
            qm_residual = B - (A * cos_d)  # simplified residual
            phi_residual = B - A  # raw prediction error
        else:
            qm_residual = B - A
            phi_residual = B - A

        # Falsification verdict:
        # If the prediction (A) matches the observation (B), the model is CONFIRMED.
        # If they diverge significantly, the model is FALSIFIED.
        tolerance = 0.15  # 15% tolerance for CI decisions

        if isinstance(path_class, str):
            is_symmetric = path_class == DiscriminationClass.NON_DISCRIMINATING_SYMMETRIC
        else:
            is_symmetric = path_class is DiscriminationClass.NON_DISCRIMINATING_SYMMETRIC

        if is_symmetric or abs(A - B) <= tolerance:
            verdict = "CONFIRMED"
            falsified = False
        elif abs(A - B) > 0.5:
            verdict = "FALSIFIED"
            falsified = True
        else:
            verdict = "INDETERMINATE"
            falsified = False

        result = FalsificationResult(
            label=label,
            agent_name=self.agent_name,
            path_class=path_class if isinstance(path_class, str) else path_class.value,
            qm_residual=qm_residual,
            phi_residual=phi_residual,
            qm_visibility=v_qm,
            phi_visibility=v_phi,
            verdict=verdict,
            epistemic_boundary=self._epistemic_boundary(),
            falsified=falsified,
        )

        self._record_in_ledger(result, pred, observed, phase)
        self.predictions.pop(label, None)
        self.results.append(result)
        return result

    def _record_in_ledger(
        self,
        result: FalsificationResult,
        pred: AgentPrediction,
        observed: float,
        phase: float,
    ) -> None:
        agent_key = self.agent_name
        if agent_key not in self._ledger["agents"]:
            self._ledger["agents"][agent_key] = {
                "observations": [],
                "total": 0,
                "confirmed": 0,
                "falsified": 0,
                "indeterminate": 0,
            }

        agent_record = self._ledger["agents"][agent_key]
        agent_record["observations"].append({
            "label": result.label,
            "frozen_prediction": {
                "predicted": pred.predicted,
                "confidence": pred.confidence,
                "timestamp": pred.timestamp,
            },
            "raw_observation": {
                "observed": observed,
                "phase": phase,
                "timestamp": time.time(),
            },
            "prediction_error": observed - pred.predicted,
            "verdict": result.verdict,
            "path_class": result.path_class,
            "qm_residual": result.qm_residual,
            "phi_residual": result.phi_residual,
            "qm_visibility": result.qm_visibility,
            "phi_visibility": result.phi_visibility,
            "timestamp": time.time(),
        })
        agent_record["pending_predictions"].pop(
            result.label, None
        )
        agent_record["total"] += 1
        self._ledger["total_observations"] += 1

        if result.verdict == "CONFIRMED":
            agent_record["confirmed"] += 1
        elif result.verdict == "FALSIFIED":
            agent_record["falsified"] += 1
            self._ledger["total_falsified"] += 1
        else:
            agent_record["indeterminate"] += 1

        self._save_ledger()

    def score(self) -> dict[str, Any]:
        """Return current committed scores."""
        with self._ledger_transaction():
            return self._score_locked()

    def _score_locked(self) -> dict[str, Any]:
        agent_record = self._ledger["agents"].get(self.agent_name, {})
        # Only complete, independently inspectable evidence can influence
        # model confirmation/falsification. Legacy totals remain historical.
        completed = [
            item for item in agent_record.get("observations", [])
            if isinstance(item.get("frozen_prediction"), dict)
            and isinstance(item.get("raw_observation"), dict)
        ]
        scored = {
            "CONFIRMED": sum(item["verdict"] == "CONFIRMED" for item in completed),
            "FALSIFIED": sum(item["verdict"] == "FALSIFIED" for item in completed),
            "INDETERMINATE": sum(item["verdict"] == "INDETERMINATE" for item in completed),
        }
        return {
            "agent": self.agent_name,
            "total_observations": len(completed),
            "confirmed": scored["CONFIRMED"],
            "falsified": scored["FALSIFIED"],
            "indeterminate": scored["INDETERMINATE"],
            "historical_unverified": agent_record.get("total", 0) - len(completed),
            "epistemic_boundary": self._epistemic_boundary(),
            "phi": PHI,
            "alpha": ALPHA,
            "beta": BETA,
            "alpha_plus_beta": ALPHA + BETA,
        }

    def falsify(self) -> dict[str, Any]:
        """Run the self-falsification loop and return the verdict."""
        score = self.score()
        total = score["total_observations"]
        if total == 0:
            return {
                "verdict": "NO_DATA",
                "agent": self.agent_name,
                "epistemic_boundary": self._epistemic_boundary(),
                "message": "No observations recorded yet.",
            }

        falsified_rate = score["falsified"] / total
        confirmed_rate = score["confirmed"] / total

        if falsified_rate > 0.5:
            model_status = "MODEL_FALSIFIED"
            recommendation = "Agent model has >50% falsification rate. Pattern registry or fix engine needs revision."
        elif confirmed_rate > 0.8:
            model_status = "MODEL_CONFIRMED"
            recommendation = "Agent model is performing well (>80% confirmed)."
        else:
            model_status = "MODEL_INDETERMINATE"
            recommendation = "Agent model needs more observations to reach a verdict."

        return {
            "verdict": model_status,
            "agent": self.agent_name,
            "total_observations": total,
            "confirmed": score["confirmed"],
            "falsified": score["falsified"],
            "indeterminate": score["indeterminate"],
            "falsified_rate": falsified_rate,
            "confirmed_rate": confirmed_rate,
            "recommendation": recommendation,
            "epistemic_boundary": self._epistemic_boundary(),
            "phi": PHI,
            "alpha_plus_beta": ALPHA + BETA,
        }

    def summary(self) -> dict[str, Any]:
        """Full brain summary for this agent."""
        return {
            "agent": self.agent_name,
            "score": self.score(),
            "falsification": self.falsify(),
            "recent_results": [
                {
                    "label": r.label,
                    "verdict": r.verdict,
                    "path_class": r.path_class,
                    "qm_residual": r.qm_residual,
                    "phi_residual": r.phi_residual,
                }
                for r in self.results[-10:]
            ],
        }

    def run_self_test(self) -> dict[str, Any]:
        """Run the Genesis X brain's self-test."""
        return self_test() if _brain_imported else {"SELF_TEST": "SKIPPED"}


def brain_gate(agent_name: str, label: str, predicted: float, observed: float,
               confidence: float, phase: float = 0.0,
               repo_path: str | Path = ".") -> FalsificationResult:
    """One-shot falsification gate for any bot.

    Usage in a workflow:

        from garvis_brain_adapter import brain_gate

        result = brain_gate(
            agent_name="ci-fix-bot",
            label="fix-yaml-quotes",
            predicted=1.0,      # expected success
            observed=1.0,       # actual success
        )

        if result.falsified:
            print("❌ Model falsified — fix engine needs revision")
        else:
            print("✅ Model confirmed")
    """
    brain = BrainAdapter(agent_name=agent_name, repo_path=repo_path)
    brain.predict(label=label, predicted=predicted, confidence=confidence)
    result = brain.observe(label=label, observed=observed, phase=phase)
    return result


def epistemic_boundary() -> dict[str, str]:
    """Return the epistemic boundary for all GARVIS agents."""
    return {
        "canonical_lattice_law": "HYPOTHESIS_UNDER_TEST",
        "interference_discriminator": "HYPOTHESIS_UNDER_TEST",
        "discriminator_empirical_status": "NOT_EVALUATED",
        "agi": "NOT_ESTABLISHED",
        "consciousness": "NOT_ESTABLISHED",
        "new_physics": "NOT_ESTABLISHED",
        "value_authority": "HUMAN_CREATOR_LAW",
        "theology_status": "VALUE_GUIDANCE_NOT_PHYSICAL_PROOF",
        "note": "Mathematical consistency and software PASS do not establish physical truth. Faith and identity may guide values and approval; they are not treated as laboratory evidence.",
    }
