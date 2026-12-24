"""Persistent automatic GARVIS heartbeat service."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import math
import os
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from .article_xix_learning import freeze_math
from .article_xix_math import Measurement, positive, rsi_transition
from .brain_binding import HeartbeatBrainBinding
from .creator_authority import CreatorAuthority
from .episodes.filer import EpisodeFiler, EpisodeOrderError
from .episodes.rsi_verification import (
    RSIVerification,
    assess_episode,
    committed_advance_allowed,
)
from .genesis_context import ContextMemory
from .heartbeat_kernel import (
    CycleStatus,
    HeartbeatKernel,
    OABState,
    PredictionWitnessLedger,
    SideEffectQueue,
)
from .heartbeat_self_dialogue import (
    build_internal_dialogue,
    observe_system,
)
from .prime_oab_reciprocal import (
    PHASE_NAMES,
    oab_wrap_phase_index,
)
from .raw_observation import raw_observation, raw_observation_from_measurements
from .self_authority import GarvisSelfAuthority, InternalAction, require_self_authority

if TYPE_CHECKING:
    from .memory_lifecycle import MemoryStore


def alpha_omega_closure(next_phase: str | None) -> tuple[str, str]:
    """Return the actual current phase and CONSOLIDATE->phase closure label.

    Omega is CONSOLIDATE (end of the nine-phase heartbeat). Alpha is
    whatever ``oab_wrap_phase_index`` maps that omega index to. The
    checkpoint records the observed next phase, not a hardcoded success.
    """
    omega = "CONSOLIDATE"
    observed = next_phase if isinstance(next_phase, str) and next_phase else ""
    if not observed:
        observed = PHASE_NAMES[oab_wrap_phase_index(PHASE_NAMES.index(omega))]
    return observed, f"{omega}->{observed}"


class EpisodeSource(TypedDict):
    producing_component: str
    source: str
    source_time: str


class AutomaticHeartbeatService:
    def __init__(
        self,
        root: Path,
        interval_seconds: float = 1.0,
        creator_authority: CreatorAuthority | None = None,
        self_authority: GarvisSelfAuthority | None = None,
        repository_root: Path | None = None,
        speak: bool = False,
        initial_rsi: float | None = None,
        episode_memory: MemoryStore | None = None,
    ) -> None:
        """Open local ledgers, restore the checkpoint, and reconcile committed results."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.interval_seconds = max(0.0, float(interval_seconds))
        self.creator_authority = creator_authority or CreatorAuthority()
        self.self_authority = self_authority or GarvisSelfAuthority()
        self.repository_root = (
            Path(repository_root).expanduser().resolve()
            if repository_root is not None
            else Path.cwd().resolve()
        )
        self.speak = bool(speak)
        self._last_spoken_digest = ""

        require_self_authority(
            self.self_authority,
            InternalAction.HEARTBEAT,
        )

        self.brain = HeartbeatBrainBinding(self._read_state().get("brain_checkpoint"))
        self.predictions = PredictionWitnessLedger(self.root / "heartbeat_predictions.sqlite3")
        self.side_effects = SideEffectQueue(self.root / "heartbeat_side_effects.sqlite3")
        # Episode files sit beside the witness ledger. Opening them reads the
        # last checkpoint and any ACT receipt that never reached LEARN.
        self.episodes = EpisodeFiler(self.root / "episodes")
        self.episode_memory = episode_memory
        self.episode_restart = self.episodes.restart_view()
        self.kernel = HeartbeatKernel(
            self.predictions,
            self.side_effects,
            episode_filer=self.episodes,
        )
        self.sequence = self._load_sequence()
        self.rebound_count = self._load_rebound_count()
        saved = self._read_state()
        self.context_memory = ContextMemory.restore(saved.get("genesis_context", {}))
        stored_rsi = saved.get("article_xix_rsi")
        self.rsi = (
            positive(stored_rsi)
            if stored_rsi is not None
            else (positive(initial_rsi) if initial_rsi is not None else None)
        )
        self.rsi_record = saved.get("article_xix_rsi_record")
        # Shadow RSI is a separate lane. A key stuffed into this checkpoint
        # is ignored so it cannot become the committed value.
        self._post_raw: Mapping[str, object] | None = None
        self.shadow_rsi: float | None = None
        self.shadow_record: dict[str, Any] | None = None
        self._shadow_cycles: set[str] = set()
        self._applied_keys: set[tuple[str, str]] = set()
        self._load_shadow()
        self._receipt = saved.get("committed_rsi_receipt")
        self._export_blocked = False
        # Older checkpoints identify their last incorporated cycle by UUID.
        anchor = self.predictions.db.execute(
            "SELECT MAX(r.rowid) FROM results r JOIN frozen_predictions p "
            "ON p.prediction_id = r.prediction_id WHERE p.cycle_id = ?",
            (saved.get("last_cycle_id"),),
        ).fetchone()[0]
        self._brain_result_rowid = int(saved.get("brain_result_rowid", anchor or 0))
        try:
            self._load_applied()
            self._recover_brain_results()
            self._recover_episode_memory()
            self._retry_receipt()
        except BaseException:
            self.close()
            raise

    def _recover_episode_memory(self) -> None:
        """Restore committed native receipts without new learning."""
        if self.episode_memory is None:
            return

        episode_root = self.root / "episodes"

        with self.episodes.recovery_checkpoint_index():
            for directory in sorted(episode_root.iterdir()):
                if not directory.is_dir() or directory.is_symlink():
                    continue

                cycle_id = directory.name

                if not cycle_id.startswith("hb_"):
                    continue

                try:
                    if self.episodes.latest_committed_stage(cycle_id) != "LEARN":
                        continue
                    self.episode_memory.remember_episode(self.episodes, cycle_id)
                except (EpisodeOrderError, ValueError, KeyError, TypeError) as exc:
                    logging.getLogger(__name__).warning(
                        "Historical episode %s rejected during recovery (%s)",
                        cycle_id,
                        type(exc).__name__,
                    )

    @property
    def _receipt_pending(self) -> Path:
        return self.root / "episode-receipt.pending"

    def _retry_receipt(self) -> None:
        if not self._receipt_pending.exists():
            return
        if self.episode_memory is None:
            raise RuntimeError("Pending episode requires the original memory store")
        pending = json.loads(self._receipt_pending.read_text(encoding="utf-8"))
        self.episode_memory.remember_episode(self.episodes, pending["cycle_id"])
        self._receipt_pending.unlink()

    @property
    def state_path(self) -> Path:
        """Return the atomic heartbeat checkpoint path."""
        return self.root / "heartbeat_state.json"

    def _read_state(self) -> Mapping[str, Any]:
        """Read the checkpoint, treating only a missing file as empty state."""
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Malformed checkpoint")
            return raw
        except FileNotFoundError:
            return {}

    def _load_sequence(self) -> int:
        """Restore the saved heartbeat sequence or start at zero."""
        try:
            return int(self._read_state().get("sequence", 0))
        except (TypeError, ValueError):
            return 0

    def _load_rebound_count(self) -> int:
        """Restore the recorded retry count or start at zero."""
        try:
            return int(self._read_state().get("rebound_count", 0))
        except (TypeError, ValueError):
            return 0

    def _persist_state(self, state: OABState) -> None:
        """Save cycle health, learning counters, and the consumed-result cursor together."""
        raw_pre = state.raw_pre if isinstance(state.raw_pre, Mapping) else {}
        raw_post = state.raw_post if isinstance(state.raw_post, Mapping) else {}
        current_phase, closure = alpha_omega_closure(
            raw_post.get("next_phase") if isinstance(raw_post, Mapping) else None
        )

        payload = {
            "sequence": self.sequence,
            "last_cycle_id": state.cycle_id,
            "last_cycle_status": state.status.value,
            "last_artifact_sha256": state.artifact_sha256,
            "pending_protected_actions": self.side_effects.pending_count(),
            "creator": self.creator_authority.creator,
            "authority_source": self.creator_authority.authority_source,
            "pid": os.getpid(),
            "updated_at": time.time(),
            "heartbeat_version": "v2-smart",
            "current_phase": current_phase,
            "phase_flow": list(PHASE_NAMES) + [current_phase],
            "alpha_omega_closure": closure,
            "witness_capture": "automatic_non_blocking",
            "rebound_count": self.rebound_count,
            "system_observation": raw_pre.get("system", {}),
            "internal_dialogue": raw_post.get(
                "internal_dialogue",
                state.provenance.get("internal_dialogue", {}),
            ),
            "phi_status": "HYPOTHESIS_UNDER_TEST",
            "brain": raw_post.get("brain", state.prediction.get("brain", {})),
            "genesis_context": self.context_memory.checkpoint(),
            "brain_checkpoint": self.brain.checkpoint(),
            "brain_result_rowid": self._brain_result_rowid,
            "article_xix_rsi": self.rsi,
            "article_xix_rsi_record": self.rsi_record,
            "contradictions": list(state.contradictions),
            "episode_root": "episodes",
            "episode_last_stage": (
                None
                if self.episode_restart.last_checkpoint is None
                else self.episode_restart.last_checkpoint.stage
            ),
            "episode_outstanding_act": (
                None
                if self.episode_restart.outstanding_act is None
                else self.episode_restart.outstanding_act.record_id
            ),
        }

        self._write_state(payload)

    def _write_state(self, payload: Mapping[str, Any]) -> None:
        """Atomically replace the checkpoint and its incorporated-result cursor."""
        forbidden = {
            "article_xix_shadow_rsi",
            "article_xix_shadow_record",
            "shadow_rsi",
        }
        if forbidden.intersection(payload):
            raise RuntimeError("shadow RSI cannot be written into the heartbeat checkpoint")
        payload = dict(payload, committed_rsi_receipt=self._receipt)
        temporary = self.state_path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.state_path)
        directory = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _file_episode_tail(self, state: OABState) -> None:
        """Append RAW_POST through LEARN after the kernel has frozen ACT.

        A queued protected action stays an outstanding ACT receipt. LEARN
        commits the memory reference and the Article XIX transition together.
        """

        if state.status is CycleStatus.QUEUED_PROTECTED_ACTION:
            return
        if self.episodes.latest_committed_stage(state.cycle_id) != "ACT":
            return
        source_time = HeartbeatKernel._source_time(state.raw_pre)
        post = state.raw_post if state.raw_post is not None else {"error": state.error}
        diff = state.diff if state.diff is not None else {"unavailable": True}
        units = (
            "sequence_steps"
            if isinstance(diff, Mapping) and "sequence_residual" in diff
            else "unavailable"
        )
        common: EpisodeSource = {
            "producing_component": "garvis.heartbeat_service",
            "source": "heartbeat.learn",
            "source_time": source_time,
        }
        post_body = dict(post) if isinstance(post, Mapping) else {"unstructured": post}
        if self._post_raw is not None:
            post_body["measured_observation"] = raw_observation(
                self._post_raw.get("observer"),
                self._post_raw.get("actor"),
                self._post_raw.get("bridge"),
                source="heartbeat.measured_raw_post",
                source_time=source_time,
                units="dimensionless",
            )
        self.episodes.append_raw_post(
            state.cycle_id,
            body=post_body,
            units="unavailable",
            **common,
        )
        self.episodes.append_diff(
            state.cycle_id,
            body=diff,
            units=units,
            **common,
        )
        assessment = assess_episode(self.episodes, state.cycle_id)
        failed = state.status is CycleStatus.FAILED or bool(state.contradictions)
        advance = (
            not failed
            and self.rsi is not None
            and committed_advance_allowed(assessment)
            and not self._already_applied(assessment)
        )
        if failed:
            outcome = "FAILED"
        elif advance:
            outcome = "VERIFIED"
        else:
            outcome = "AMBIGUOUS"
        caller_claimed = (
            isinstance(state.verification, Mapping)
            and state.verification.get("article_xix_caller_claimed_verified") is True
        )
        stored_verification = assessment.as_dict()
        stored_verification["caller_claimed_verified"] = caller_claimed
        stored_verification["caller_flag_ignored"] = True
        self.episodes.append_verify(
            state.cycle_id,
            outcome=outcome,
            body={
                "outcome": outcome,
                "verification": dict(state.verification),
                "contradictions": list(state.contradictions),
                "rsi_verification": stored_verification,
            },
            units="unavailable",
            **common,
        )
        witness = state.prediction.get("article_xix_learning")
        witness_coherence = witness.get("coherence") if isinstance(witness, dict) else None
        coherence = assessment.coherence if advance else witness_coherence
        if state.contradictions:
            hold_reason = "prediction contradictions retained; RSI held"
        elif state.status is CycleStatus.FAILED:
            hold_reason = "cycle failed; RSI held"
        elif advance:
            hold_reason = None
        else:
            hold_reason = assessment.reason
        self.episodes.append_learn(
            state.cycle_id,
            previous=self.rsi,
            coherence=coherence,
            claim=(
                "Measured RAW_POST matched the PREDICT hash frozen before ACT." if advance else None
            ),
            memory_ref=f"heartbeat_state.json#{state.cycle_id}",
            units="unavailable",
            hold_reason=hold_reason,
            **common,
        )
        if advance:
            applied = self.submit_episode_report(state.cycle_id)
            if applied.get("accepted") is not True:
                raise RuntimeError(
                    "empirical episode was filed as verified but committed RSI did not move"
                )

    def _recover_brain_results(self, persist: bool = True) -> None:
        """Replay committed results after the checkpoint without repeating actions.

        Result row IDs and the brain counters are saved together. Interrupted
        replay is safe to repeat from the prior checkpoint. Frozen predictions
        without a committed result cannot train the brain. One service owns a
        state directory; concurrent writers are not supported.
        """
        saved = dict(self._read_state())
        changed = False
        rows = self.predictions.db.execute(
            "SELECT r.rowid, p.cycle_id, p.payload_json, r.payload_json, r.recorded_at "
            "FROM results r JOIN frozen_predictions p "
            "ON p.prediction_id = r.prediction_id WHERE r.rowid > ? ORDER BY r.rowid",
            (self._brain_result_rowid,),
        )
        for rowid, cycle_id, prediction_json, result_json, recorded_at in rows:
            prediction = json.loads(prediction_json)
            result = json.loads(result_json)
            brain = prediction.get("brain")
            if not isinstance(brain, dict):
                self._brain_result_rowid = rowid
                continue
            verification = result.get("verification", {})
            if not isinstance(verification, dict):
                verification = {}
            judgment = verification.get("judgment")
            eligible = (
                isinstance(judgment, dict)
                and judgment.get("scope") == "internal_software_cycle"
                and judgment.get("verified") is True
                and ("verified" not in verification or verification["verified"] is True)
                and verification.get("contradictions") == []
                and result.get("status") == CycleStatus.COMPLETED.value
                and verification.get("article_xix_math_verified") is True
                and verification.get("sequence_verified") is True
                and verification.get("omega_to_alpha_verified") is True
                and result.get("contradictions") == []
            )
            if eligible:
                require_self_authority(self.self_authority, InternalAction.LEARN)
            self.brain.engine.cycle_id = max(self.brain.engine.cycle_id, int(brain["cycle_id"]))
            if eligible:
                self.brain.learn_verified_cycle()
                context = verification.get("genesis_context_observation")
                if isinstance(context, dict) and context.get("verified") is True:
                    key, value = context.get("key"), context.get("value")
                    if (
                        key in ("main", "other", "unknown")
                        and type(value) is int
                        and value in (0, 1)
                    ):
                        self.context_memory.learn(key, value, verified=True)
            witness = prediction.get("article_xix_learning")
            model_only_pass = (
                isinstance(witness, dict)
                and eligible
                and prediction.get("article_xix_scope") == "MATHEMATICAL_MODEL"
                and verification.get("article_xix_math_verified") is True
            )
            if model_only_pass:
                # The model self-check updates the shadow lane only.
                # Committed RSI is applied later from a filed empirical episode.
                self._record_model_shadow(str(cycle_id), witness)
            self.submit_episode_report(str(cycle_id))
            if verification.get("sequence_verified") is True:
                self.sequence = max(self.sequence, int(prediction["next_sequence"]))
            self._brain_result_rowid = rowid
            saved.update(
                {
                    "sequence": self.sequence,
                    "last_cycle_id": cycle_id,
                    "last_cycle_status": result["status"],
                    "last_artifact_sha256": result.get("artifact_sha256"),
                    "brain": brain,
                    "genesis_context": self.context_memory.checkpoint(),
                    "brain_checkpoint": self.brain.checkpoint(),
                    "brain_result_rowid": rowid,
                    "article_xix_rsi": self.rsi,
                    "article_xix_rsi_record": self.rsi_record,
                    "contradictions": result.get("contradictions", []),
                    # Recovery must not make an old cycle appear freshly executed.
                    "updated_at": recorded_at,
                }
            )
            changed = True
        if changed and persist:
            self._write_state(saved)

    def _speak_dialogue(self, dialogue: Mapping[str, Any]) -> None:
        """Print changed internal dialogue only when speech output is enabled."""
        if not self.speak or not dialogue:
            return

        rendered = json.dumps(dialogue, sort_keys=True)
        digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        if digest == self._last_spoken_digest:
            return

        self._last_spoken_digest = digest
        print(
            "GARVIS[Observer]: " + str(dialogue.get("observer", "")),
            flush=True,
        )
        print(
            "GARVIS[Skeptic]: " + str(dialogue.get("skeptic", "")),
            flush=True,
        )
        print(
            "GARVIS[Planner]: " + str(dialogue.get("planner", "")),
            flush=True,
        )

    def run_once(
        self,
        measurements: Mapping[str, Measurement] | None = None,
        *,
        measurements_verified: bool = False,
        mathematical_model_only: bool = False,
        phase: float | None = None,
        phase_unit: str = "unavailable",
        post_raw: Mapping[str, object] | None = None,
    ) -> OABState:
        """Reconcile durable results and run one governed heartbeat cycle.

        ``measurements_verified`` is stored and ignored. ``post_raw`` is the
        measured observer, actor, and bridge written into RAW_POST after ACT.
        Committed RSI moves only when that measurement matches the frozen
        PREDICT. ``mathematical_model_only`` keeps the result on the shadow lane.
        """
        if self._export_blocked:
            raise RuntimeError("Reopen service to reconcile RSI export")
        self._recover_brain_results()
        self._retry_receipt()
        self._post_raw = post_raw
        math_input = freeze_math(self.rsi, measurements)
        raw_obs = raw_observation_from_measurements(
            measurements,
            phase=phase,
            phase_unit=phase_unit,
            source="heartbeat.run_once",
        )

        def observe() -> Mapping[str, Any]:
            """Capture the current sequence and read-only repository evidence."""
            snapshot = observe_system(
                self.repository_root,
                self.side_effects.pending_count(),
            )
            return {
                "sequence": self.sequence,
                "pending_protected_actions": (self.side_effects.pending_count()),
                "observed_at": time.time(),
                "system": snapshot.to_payload(),
                "raw_observations": raw_obs,
            }

        def predict(pre: Mapping[str, Any]) -> Mapping[str, Any]:
            """Assess repository availability and predict the next internal sequence."""
            system = dict(pre.get("system", {}))
            # Article XIX: freeze the numerical expectation before cognition.
            math_witness = {
                "sequence_before": int(pre["sequence"]),
                "sequence_delta": 1,
                "sequence_expected": int(pre["sequence"]) + 1,
            }
            require_self_authority(self.self_authority, InternalAction.REASON)
            require_self_authority(self.self_authority, InternalAction.PREDICT)
            brain = self.brain.assess(system)
            needs_attention = bool(
                not system.get("repository_available", False)
                or system.get("dirty_paths")
                or system.get("pending_protected_actions", 0)
                or (system.get("branch") and system.get("branch") != "main")
            )
            branch = system.get("branch")
            context_key = "main" if branch == "main" else ("other" if branch else "unknown")
            return {
                "genesis_context_prediction": {
                    "key": context_key,
                    "value": self.context_memory.predict(context_key),
                },
                "next_sequence": math_witness["sequence_expected"],
                "article_xix_math": math_witness,
                "article_xix_learning": math_input,
                "raw_observations": raw_obs,
                "article_xix_scope": "MATHEMATICAL_MODEL"
                if mathematical_model_only is True
                else "MEASUREMENT",
                "heartbeat_should_continue": True,
                "system_attention_expected": needs_attention,
                "expected_return_phase": "RECEIVE",
                "brain": brain,
            }

        def propose(
            pre: Mapping[str, Any],
            pred: Mapping[str, Any],
        ) -> Mapping[str, Any]:
            """Prepare an internal observation with its frozen brain assessment."""
            snapshot = observe_system(
                self.repository_root,
                self.side_effects.pending_count(),
            )
            dialogue = build_internal_dialogue(snapshot)
            return {
                "kind": "internal_system_observation",
                "next_sequence": int(pred["next_sequence"]),
                "internal_dialogue": dialogue,
                "observed_system": dict(pre.get("system", {})),
                "brain": dict(pred["brain"]),
            }

        def plan(
            _pre: Mapping[str, Any],
            _pred: Mapping[str, Any],
            proposal: Mapping[str, Any],
        ) -> Mapping[str, Any]:
            """Describe phase progression without authorizing a repair."""
            require_self_authority(self.self_authority, InternalAction.PLAN)
            dialogue = dict(proposal["internal_dialogue"])
            return {
                "will": {"goal": "observe_internal_system", "external_action_allowed": False},
                "steps": PHASE_NAMES + ("RECEIVE",),
                "proposal_kind": proposal["kind"],
                "repair_candidate": dialogue.get(
                    "repair_candidate",
                    "no_repair_needed",
                ),
                "capability_is_not_authorization": True,
            }

        def execute_internal(
            proposal: Mapping[str, Any],
        ) -> Mapping[str, Any]:
            """Advance the sequence only after the consolidation authority check."""
            require_self_authority(
                self.self_authority,
                InternalAction.CONSOLIDATE,
            )
            self.sequence = int(proposal["next_sequence"])
            next_phase, _closure = alpha_omega_closure(
                PHASE_NAMES[oab_wrap_phase_index(PHASE_NAMES.index("CONSOLIDATE"))]
            )
            # Propagate only the sourced candidate frozen before ACT.
            # No demonstration values or unsourced targets enter runtime evidence.
            coherence_candidate = math_input.get("coherence")
            baseline = {
                "status": (
                    "HYPOTHESIS_UNDER_TEST"
                    if coherence_candidate is not None
                    else "NO_RESONANT_ESTIMATE"
                ),
                "coherence_candidate": coherence_candidate,
                "frozen_measurements": math_input.get("measurements"),
                "provenance": "frozen_article_xix_learning",
                "empirical_verified": False,
                "operational_rsi_update": False,
            }
            return {
                "sequence": self.sequence,
                "genesis_post_system": observe_system(
                    self.repository_root, self.side_effects.pending_count()
                ).to_payload(),
                "internal_dialogue": dict(proposal["internal_dialogue"]),
                "next_phase": next_phase,
                "brain": dict(proposal["brain"]),
                "phi_baseline": baseline,
            }

        def verify(
            _pre: Mapping[str, Any],
            post: Mapping[str, Any],
            pred: Mapping[str, Any],
        ) -> Mapping[str, Any]:
            """Compare sequence and return phase with the frozen prediction."""
            require_self_authority(self.self_authority, InternalAction.VERIFY)
            expected = int(pred["next_sequence"])
            observed = int(post["sequence"])
            witness = pred.get("article_xix_math", {})
            before = int(_pre["sequence"])
            math_verified = (
                witness.get("sequence_before") == before
                and witness.get("sequence_delta") == 1
                and witness.get("sequence_expected") == before + 1
                and expected == before + 1
                and observed - before == 1
            )
            contradictions = []
            if not math_verified:
                contradictions.append(
                    {
                        "claim": "Article XIX sequence invariant",
                        "expected": before + 1,
                        "observed": observed,
                    }
                )

            if expected != observed:
                contradictions.append(
                    {
                        "claim": "heartbeat sequence advanced as predicted",
                        "expected": expected,
                        "observed": observed,
                    }
                )

            if post.get("next_phase") != "RECEIVE":
                contradictions.append(
                    {
                        "claim": "omega closes directly into alpha",
                        "expected": "RECEIVE",
                        "observed": post.get("next_phase"),
                    }
                )

            pre_system = _pre.get("system", {})
            post_system = post.get("genesis_post_system", {})
            context = pred.get("genesis_context_prediction", {})
            pre_value = pre_system.get("repository_available")
            post_value = post_system.get("repository_available")
            stable = (
                type(pre_value) is bool
                and type(post_value) is bool
                and pre_value == post_value
                and pre_system.get("branch") == post_system.get("branch")
            )
            return {
                "genesis_context_observation": {
                    "key": context.get("key"),
                    "value": int(post_value) if type(post_value) is bool else None,
                    "verified": stable,
                    "prediction": context.get("value"),
                    "matched": context.get("value") == int(post_value)
                    if type(post_value) is bool and context.get("value") is not None
                    else None,
                },
                "judgment": {
                    "scope": "internal_software_cycle",
                    "verified": math_verified and not contradictions,
                    "external_action_allowed": False,
                },
                "article_xix_math_verified": math_verified,
                "article_xix_measurements_verified": False,
                "article_xix_measurements_status": "AMBIGUOUS",
                "article_xix_caller_claimed_verified": measurements_verified is True,
                "sequence_verified": expected == observed,
                "omega_to_alpha_verified": (post.get("next_phase") == "RECEIVE"),
                "phi_status": "HYPOTHESIS_UNDER_TEST",
                "contradictions": contradictions,
            }

        def learn(state: OABState) -> None:
            """Reconcile eligible committed results and persist the completed cycle state."""
            require_self_authority(
                self.self_authority,
                InternalAction.LEARN,
            )
            self._recover_brain_results(persist=False)
            self._file_episode_tail(state)
            self.episode_restart = self.episodes.restart_view()
            self._persist_state(state)
            if self.episode_memory is not None:
                if self.episodes.latest_committed_stage(state.cycle_id) == "LEARN":
                    tmp = self._receipt_pending.with_suffix(".tmp")
                    tmp.write_text(json.dumps({"cycle_id": state.cycle_id}), encoding="utf-8")
                    tmp.replace(self._receipt_pending)
                    try:
                        self._retry_receipt()
                    except sqlite3.OperationalError:
                        # The native result already committed. Retry before another action.
                        pass
            if isinstance(state.raw_post, Mapping):
                dialogue = state.raw_post.get("internal_dialogue", {})
                if isinstance(dialogue, Mapping):
                    self._speak_dialogue(dialogue)

        try:
            return self.kernel.run_cycle(
                observe=observe,
                predict=predict,
                propose=propose,
                plan=plan,
                is_protected=lambda _proposal: False,
                execute_internal=execute_internal,
                verify=verify,
                diff=lambda pred, post: {
                    "sequence_residual": abs(int(post["sequence"]) - int(pred["next_sequence"])),
                    "returned_to_receive": (post.get("next_phase") == "RECEIVE"),
                },
                learn=learn,
                self_claims=(
                    "I am GARVIS.",
                    "My heartbeat service completed a software cycle.",
                    "I am recording observations, predictions, and contradictions.",
                ),
                provenance={
                    "system": "GARVIS",
                    "service": "automatic-heartbeat-v2-smart",
                    "creator": self.creator_authority.creator,
                    "authority_source": (self.creator_authority.authority_source),
                    "math_status": "HYPOTHESIS_UNDER_TEST",
                    "dialogue_status": "INTERNAL_DIALOGUE_NOT_EVIDENCE",
                },
            )
        finally:
            self._post_raw = None

    def run_forever(self) -> None:
        """Run heartbeat cycles with bounded backoff after failures."""
        backoff = max(0.1, self.interval_seconds or 0.1)

        while True:
            wait_seconds = self.interval_seconds
            try:
                state = self.run_once()
                if state.status is CycleStatus.FAILED:
                    self.rebound_count += 1
                    wait_seconds = backoff
                    backoff = min(30.0, backoff * 2.0)
                else:
                    backoff = max(
                        0.1,
                        self.interval_seconds or 0.1,
                    )
            except KeyboardInterrupt:
                raise
            except Exception:
                self.rebound_count += 1
                wait_seconds = backoff
                backoff = min(30.0, backoff * 2.0)

            # This cadence is represented as Alpha/RECEIVE state.
            # It is scheduler time, not a claim that cognition stopped.
            time.sleep(max(0.0, wait_seconds))

    def health(self) -> Mapping[str, Any]:
        """Report persisted cycle health with freshness and contradiction checks."""
        state = dict(self._read_state())
        updated_at = float(state.get("updated_at", 0.0) or 0.0)
        age_seconds = None if updated_at <= 0.0 else max(0.0, time.time() - updated_at)
        freshness_window = max(
            5.0,
            self.interval_seconds * 3.0,
        )

        running = age_seconds is not None and age_seconds <= freshness_window
        healthy = (
            running
            and state.get("last_cycle_status") == CycleStatus.COMPLETED.value
            and not state.get("contradictions")
        )

        state["heartbeat_running"] = running
        state["episode_receipt_pending"] = self._receipt_pending.exists()
        state["export_blocked"] = self._export_blocked
        state["heartbeat_healthy"] = (
            healthy
            and not state["episode_receipt_pending"]
            and not self._export_blocked
        )
        state["age_seconds"] = age_seconds
        state["freshness_window_seconds"] = freshness_window
        state["phi_status"] = "HYPOTHESIS_UNDER_TEST"
        state.setdefault("current_phase", "RECEIVE")
        state.setdefault(
            "alpha_omega_closure",
            "CONSOLIDATE->RECEIVE",
        )
        state.setdefault(
            "witness_capture",
            "automatic_non_blocking",
        )
        state.setdefault("rebound_count", self.rebound_count)
        state["article_xix_shadow_rsi"] = self.shadow_rsi
        state["article_xix_shadow_record"] = self.shadow_record
        state["article_xix_shadow_feeds_committed"] = False
        state["article_xix_shadow_feeds_checkpoint"] = False
        return state

    def submit_episode_report(
        self,
        cycle_id: str,
        *,
        episode_nonce: str | None = None,
        predict_sha256: str | None = None,
        report_chain: str | None = None,
    ) -> dict[str, Any]:
        """Move committed RSI from one empirical episode, or reject the report.

        A report is stale when its nonce, PREDICT hash, or chain head disagrees
        with the filed episode. A second submission of the same nonce and
        PREDICT hash is a replay. Model-only episodes and undefined C do not
        move committed RSI. The caller-supplied verified flag is not read.
        """

        try:
            records = self.episodes.replay(cycle_id)
            self.episodes.validate_chain(cycle_id)
        except EpisodeOrderError:
            return self._rsi_decision(False, "chain_broken", cycle_id)
        assessment = assess_episode(self.episodes, cycle_id)
        learned = _latest_learn(records)
        if learned is None:
            return self._rsi_decision(False, assessment.reason, cycle_id, assessment)
        head = learned.get("chain_sha256")
        nonce = assessment.episode_nonce
        predict = assessment.predict_sha256
        if not isinstance(head, str) or not nonce or not predict:
            return self._rsi_decision(False, "stale", cycle_id, assessment)
        if episode_nonce is not None and episode_nonce != nonce:
            return self._rsi_decision(False, "stale", cycle_id, assessment)
        if predict_sha256 is not None and predict_sha256 != predict:
            return self._rsi_decision(False, "stale", cycle_id, assessment)
        if report_chain is not None and report_chain != head:
            return self._rsi_decision(False, "stale", cycle_id, assessment)
        if (nonce, predict) in self._applied_keys:
            return self._rsi_decision(False, "replayed", cycle_id, assessment)
        if not assessment.chain_intact:
            return self._rsi_decision(False, "chain_broken", cycle_id, assessment)
        if not committed_advance_allowed(assessment):
            return self._rsi_decision(False, assessment.reason, cycle_id, assessment)
        if self.rsi is None or assessment.coherence is None:
            reason = "no_committed_rsi" if self.rsi is None else "undefined_c"
            return self._rsi_decision(False, reason, cycle_id, assessment)
        try:
            transition = rsi_transition(self.rsi, assessment.coherence, "VERIFIED")
        except (TypeError, ValueError):
            return self._rsi_decision(False, "undefined_c", cycle_id, assessment)
        body = learned.get("body")
        recorded = body.get("state_transition") if isinstance(body, Mapping) else None
        if not isinstance(recorded, Mapping) or recorded.get("updated") is not True:
            return self._rsi_decision(False, "incomplete", cycle_id, assessment)
        recorded_next = recorded.get("next_state")
        if not isinstance(recorded_next, (int, float)) or not _same_number(
            recorded_next, transition.next_state
        ):
            return self._rsi_decision(False, "stale", cycle_id, assessment)
        applied = {
            "cycle_id": cycle_id,
            "episode_nonce": nonce,
            "predict_sha256": predict,
            "chain_sha256": head,
            "next_state": transition.next_state,
            "feeds_shadow": False,
        }
        # Single writer. Keep the prior brain cursor until its own checkpoint.
        # A crash before replacement replays the episode. After replacement
        # the receipt and RSI are indivisible and only export may be pending.
        if self._export_blocked:
            raise RuntimeError("Reopen service to reconcile RSI export")
        self._export_blocked = True
        applied["receipt_number"] = len(self._applied_keys) + 1
        self._receipt = applied
        saved = dict(self._read_state())
        saved.update(article_xix_rsi=transition.next_state,
                     article_xix_rsi_record=asdict(transition))
        self._write_state(saved)
        self._append_jsonl(self.root / "rsi_empirical_applied.jsonl", applied)
        self._export_blocked = False
        self._applied_keys.add((nonce, predict))
        self.rsi_record = asdict(transition)
        self.rsi = transition.next_state
        return self._rsi_decision(True, "accepted", cycle_id, assessment)

    def _rsi_decision(
        self,
        accepted: bool,
        reason: str,
        cycle_id: str,
        assessment: RSIVerification | None = None,
    ) -> dict[str, Any]:
        return {
            "accepted": accepted,
            "reason": reason,
            "cycle_id": cycle_id,
            "committed_rsi": self.rsi,
            "shadow_rsi": self.shadow_rsi,
            "verification": None if assessment is None else assessment.as_dict(),
        }

    def _already_applied(self, assessment: RSIVerification) -> bool:
        if not assessment.episode_nonce or not assessment.predict_sha256:
            return False
        return (assessment.episode_nonce, assessment.predict_sha256) in self._applied_keys

    def _record_model_shadow(self, cycle_id: str, witness: Mapping[str, Any]) -> None:
        """Record one model-only transition where it cannot restore committed RSI."""

        if cycle_id in self._shadow_cycles:
            return
        previous = self.shadow_rsi if self.shadow_rsi is not None else self.rsi
        transition = _model_shadow_transition(previous, witness)
        record: dict[str, Any] = {
            "lane": "shadow",
            "kind": "MODEL_ONLY",
            "cycle_id": cycle_id,
            "feeds_committed_rsi": False,
            "feeds_checkpoint": False,
        }
        record.update(transition)
        self._append_jsonl(self.root / "shadow_rsi.jsonl", record)
        self._shadow_cycles.add(cycle_id)
        self.shadow_record = record
        if transition.get("updated") is True and isinstance(
            transition.get("next_state"), (int, float)
        ):
            self.shadow_rsi = float(transition["next_state"])

    def _load_shadow(self) -> None:
        for row in _read_jsonl(self.root / "shadow_rsi.jsonl"):
            cycle_id = row.get("cycle_id")
            if isinstance(cycle_id, str):
                self._shadow_cycles.add(cycle_id)
            self.shadow_record = row
            if row.get("updated") is True and isinstance(row.get("next_state"), (int, float)):
                self.shadow_rsi = float(row["next_state"])

    def _load_applied(self) -> None:
        path = self.root / "rsi_empirical_applied.jsonl"
        rows = _read_jsonl(path)
        if path.exists():
            data = path.read_bytes()
            if data and (not data.endswith(b"\n") or len(data.splitlines()) != len(rows)):
                raise ValueError("Damaged RSI journal requires review")
        with self.episodes.recovery_checkpoint_index():
            prior = None
            for index, row in enumerate(rows, 1):
                key = row["episode_nonce"], row["predict_sha256"]
                if key in self._applied_keys or not all(isinstance(x, str) and x for x in key):
                    raise ValueError("Invalid RSI receipt history")
                self._verify_receipt(row, prior, index)
                prior = row["next_state"]
                self._applied_keys.add(key)
        receipt = self._receipt
        if receipt is None:
            if rows and not _same_number(rows[-1]["next_state"], self._read_state().get("article_xix_rsi")):
                raise ValueError("Legacy RSI divergence requires independent reconciliation")
            return
        key = receipt["episode_nonce"], receipt["predict_sha256"]
        if not _same_number(receipt["next_state"], self.rsi):
            raise ValueError("Checkpoint RSI mismatch")
        if receipt["receipt_number"] != len(rows) + int(key not in self._applied_keys):
            raise ValueError("Incomplete RSI history")
        if key in self._applied_keys:
            if rows[-1] != receipt:
                raise ValueError("Divergent RSI history")
            return
        self._verify_receipt(receipt, prior, len(rows) + 1)
        self._append_jsonl(path, receipt)
        self._applied_keys.add(key)

    def _verify_receipt(
        self, row: Mapping[str, Any], prior: float | None, index: int
    ) -> None:
        """Reconcile a historical or pending receipt without advancing RSI."""
        cycle = row["cycle_id"]
        self.episodes.validate_chain(cycle)
        learned = _latest_learn(self.episodes.replay(cycle))
        assessment = assess_episode(self.episodes, cycle)
        if (
            not learned
            or learned["chain_sha256"] != row["chain_sha256"]
            or not committed_advance_allowed(assessment)
            or row["episode_nonce"] != assessment.episode_nonce
            or row["predict_sha256"] != assessment.predict_sha256
            or row.get("receipt_number", index) != index
            or row.get("feeds_shadow") is not False
            or assessment.coherence is None
        ):
            raise ValueError("Cannot reconcile RSI evidence")
        transition = learned["body"]["state_transition"]
        previous = transition["previous"]
        if prior is not None and not _same_number(previous, prior):
            raise ValueError("Discontinuous RSI history")
        expected = rsi_transition(previous, assessment.coherence, "VERIFIED")
        if (
            transition["updated"] is not True
            or not _same_number(transition["next_state"], expected.next_state)
            or not _same_number(row["next_state"], expected.next_state)
        ):
            raise ValueError("Inconsistent RSI transition")

    @staticmethod
    def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

    def close(self) -> None:
        """Close the prediction and side-effect ledger connections."""
        self.predictions.close()
        self.side_effects.close()


def _latest_learn(records: list[dict[str, Any]]) -> Mapping[str, Any] | None:
    learned = [
        record
        for record in records
        if record.get("stage") == "LEARN" and not record.get("corrects")
    ]
    if not learned:
        return None
    return learned[-1]


def _model_shadow_transition(
    previous: float | None,
    witness: Mapping[str, Any],
) -> dict[str, Any]:
    """Recompute C and step the shadow lane. Never returns a committed write."""

    hold: dict[str, Any] = {
        "previous": previous,
        "candidate": None,
        "next_state": previous,
        "verification": "AMBIGUOUS",
        "updated": False,
    }
    if previous is None:
        return hold
    raw = witness.get("measurements")
    if not isinstance(raw, dict):
        return hold
    try:
        frozen = freeze_math(
            None,
            {str(key): Measurement(**value) for key, value in raw.items()},
        )
        coherence = frozen.get("coherence")
        witnessed = witness.get("coherence")
        if (
            not isinstance(coherence, (int, float))
            or isinstance(coherence, bool)
            or not isinstance(witnessed, (int, float))
            or isinstance(witnessed, bool)
            or not math.isclose(float(witnessed), float(coherence), rel_tol=1e-12, abs_tol=0.0)
        ):
            return hold
        return asdict(rsi_transition(positive(previous), positive(coherence), "VERIFIED"))
    except (TypeError, ValueError, OverflowError):
        return hold


def _same_number(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    return float(left) == float(right)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows
