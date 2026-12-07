"""Persistent automatic GARVIS heartbeat service."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Optional

from .article_xix_learning import freeze_math, replay_math
from .article_xix_math import Measurement, positive
from .creator_authority import CreatorAuthority
from .episodes.filer import EpisodeFiler
from .raw_observation import raw_observation, raw_observation_from_measurements
from .brain_binding import HeartbeatBrainBinding
from .genesis_context import ContextMemory
from .self_authority import GarvisSelfAuthority, InternalAction, require_self_authority
from .heartbeat_kernel import (
    CycleStatus,
    HeartbeatKernel,
    OABState,
    PredictionWitnessLedger,
    SideEffectQueue,
    benchmark_phi,
)
from .heartbeat_self_dialogue import (
    build_internal_dialogue,
    observe_system,
)
from .prime_oab_reciprocal import (
    PHASE_NAMES,
    oab_wrap_phase_index,
)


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


class AutomaticHeartbeatService:
    def __init__(
        self,
        root: Path,
        interval_seconds: float = 1.0,
        creator_authority: Optional[CreatorAuthority] = None,
        self_authority: Optional[GarvisSelfAuthority] = None,
        repository_root: Optional[Path] = None,
        speak: bool = False,
        initial_rsi: float | None = None,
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
        self.predictions = PredictionWitnessLedger(
            self.root / "heartbeat_predictions.sqlite3"
        )
        self.side_effects = SideEffectQueue(
            self.root / "heartbeat_side_effects.sqlite3"
        )
        # Episode files sit beside the witness ledger. Opening them reads the
        # last checkpoint and any ACT receipt that never reached LEARN.
        self.episodes = EpisodeFiler(self.root / "episodes")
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
        self.rsi = positive(stored_rsi) if stored_rsi is not None else (
            positive(initial_rsi) if initial_rsi is not None else None
        )
        self.rsi_record = saved.get("article_xix_rsi_record")
        # Older checkpoints identify their last incorporated cycle by UUID.
        anchor = self.predictions.db.execute(
            "SELECT MAX(r.rowid) FROM results r JOIN frozen_predictions p "
            "ON p.prediction_id = r.prediction_id WHERE p.cycle_id = ?",
            (saved.get("last_cycle_id"),),
        ).fetchone()[0]
        self._brain_result_rowid = int(saved.get("brain_result_rowid", anchor or 0))
        try:
            self._recover_brain_results()
        except BaseException:
            self.close()
            raise

    @property
    def state_path(self) -> Path:
        """Return the atomic heartbeat checkpoint path."""
        return self.root / "heartbeat_state.json"

    def _read_state(self) -> Mapping[str, Any]:
        """Read the checkpoint, treating missing or unreadable JSON as empty state."""
        try:
            raw = json.loads(
                self.state_path.read_text(encoding="utf-8")
            )
            return raw if isinstance(raw, dict) else {}
        except (OSError, ValueError, TypeError):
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
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(self.state_path)

    def _episode_outcome(self, state: OABState) -> str:
        """Label the cycle without opening a second RSI gate.

        FAILED records a missed prediction. VERIFIED is used only when the
        existing Article XIX replay already accepted the transition.
        Everything else stays AMBIGUOUS, including a caller verification flag.
        """

        if state.status is CycleStatus.FAILED or state.contradictions:
            return "FAILED"
        record = self.rsi_record if isinstance(self.rsi_record, dict) else {}
        if record.get("verification") == "VERIFIED":
            return "VERIFIED"
        return "AMBIGUOUS"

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
        units = "sequence_steps" if isinstance(diff, Mapping) and "sequence_delta" in diff else "unavailable"
        common = {
            "producing_component": "garvis.heartbeat_service",
            "source": "heartbeat.learn",
            "source_time": source_time,
        }
        self.episodes.append_raw_post(
            state.cycle_id,
            body=post,
            units="unavailable",
            **common,
        )
        self.episodes.append_diff(
            state.cycle_id,
            body=diff,
            units=units,
            **common,
        )
        outcome = self._episode_outcome(state)
        self.episodes.append_verify(
            state.cycle_id,
            outcome=outcome,
            body={
                "outcome": outcome,
                "verification": dict(state.verification),
                "contradictions": list(state.contradictions),
            },
            units="unavailable",
            **common,
        )
        witness = state.prediction.get("article_xix_learning")
        coherence = witness.get("coherence") if isinstance(witness, dict) else None
        previous = None
        if isinstance(self.rsi_record, dict):
            previous = self.rsi_record.get("previous")
        hold_reason = None
        if state.contradictions:
            hold_reason = "prediction contradictions retained; RSI held"
        elif state.status is CycleStatus.FAILED:
            hold_reason = "cycle failed; RSI held"
        self.episodes.append_learn(
            state.cycle_id,
            previous=previous,
            coherence=coherence,
            claim=(
                "Article XIX mathematical-model replay accepted this RSI transition."
            ),
            memory_ref=f"heartbeat_state.json#{state.cycle_id}",
            units="unavailable",
            hold_reason=hold_reason,
            **common,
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
            eligible = (
                result.get("status") == CycleStatus.COMPLETED.value
                and verification.get("article_xix_math_verified") is True
                and verification.get("sequence_verified") is True
                and verification.get("omega_to_alpha_verified") is True
                and not result.get("contradictions")
            )
            if eligible:
                require_self_authority(self.self_authority, InternalAction.LEARN)
            self.brain.engine.cycle_id = max(
                self.brain.engine.cycle_id, int(brain["cycle_id"])
            )
            if eligible:
                self.brain.learn_verified_cycle()
                context = verification.get("genesis_context_observation")
                if isinstance(context, dict) and context.get("verified") is True:
                    key, value = context.get("key"), context.get("value")
                    if key in ("main", "other", "unknown") and type(value) is int and value in (0, 1):
                        self.context_memory.learn(key, value, verified=True)
            witness = prediction.get("article_xix_learning")
            if isinstance(witness, dict):
                self.rsi_record = replay_math(
                    self.rsi, witness, eligible and
                    prediction.get("article_xix_scope") == "MATHEMATICAL_MODEL" and
                    verification.get("article_xix_math_verified") is True,
                )
                # Model-only arithmetic never establishes empirical evidence.
                self.rsi = self.rsi_record["next_state"]
            if verification.get("sequence_verified") is True:
                self.sequence = max(self.sequence, int(prediction["next_sequence"]))
            self._brain_result_rowid = rowid
            saved.update({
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
            })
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
    ) -> OABState:
        """Reconcile durable results and run one governed heartbeat cycle."""
        self._recover_brain_results()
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
                "pending_protected_actions": (
                    self.side_effects.pending_count()
                ),
                "observed_at": time.time(),
                "system": snapshot.to_payload(),
                "raw_observations": raw_obs,
            }

        def predict(pre: Mapping[str, Any]) -> Mapping[str, Any]:
            """Assess repository availability and predict the next internal sequence."""
            system = dict(pre.get("system", {}))
            # Article XIX: freeze the numerical expectation before cognition.
            math_witness = {"sequence_before": int(pre["sequence"]),
                            "sequence_delta": 1,
                            "sequence_expected": int(pre["sequence"]) + 1}
            brain = self.brain.assess(system)
            needs_attention = bool(
                not system.get("repository_available", False)
                or system.get("dirty_paths")
                or system.get("pending_protected_actions", 0)
                or (
                    system.get("branch")
                    and system.get("branch") != "main"
                )
            )
            branch = system.get("branch")
            context_key = "main" if branch == "main" else ("other" if branch else "unknown")
            return {
                "genesis_context_prediction": {"key": context_key, "value": self.context_memory.predict(context_key)},
                "next_sequence": math_witness["sequence_expected"],
                "article_xix_math": math_witness,
                "article_xix_learning": math_input,
                "raw_observations": raw_obs,
                "article_xix_scope": "MATHEMATICAL_MODEL" if mathematical_model_only is True else "MEASUREMENT",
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
            dialogue = dict(proposal["internal_dialogue"])
            return {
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
                PHASE_NAMES[
                    oab_wrap_phase_index(
                        PHASE_NAMES.index("CONSOLIDATE")
                    )
                ]
            )
            observer = 1.0
            actor = 0.8
            bridge = 0.6
            target = 0.7
            baseline = dict(
                benchmark_phi(
                    observer=observer,
                    actor=actor,
                    bridge=bridge,
                    target=target,
                )
            )
            baseline["raw_inputs"] = {
                "observer": observer,
                "actor": actor,
                "bridge": bridge,
                "target": target,
            }
            baseline["raw_observation"] = raw_observation(
                observer,
                actor,
                bridge,
                source="heartbeat_service.phi_baseline",
                source_time="unavailable",
                units="dimensionless",
            )
            return {
                "sequence": self.sequence,
                "genesis_post_system": observe_system(self.repository_root, self.side_effects.pending_count()).to_payload(),
                "internal_dialogue": dict(
                    proposal["internal_dialogue"]
                ),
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
                contradictions.append({"claim": "Article XIX sequence invariant",
                                       "expected": before + 1, "observed": observed})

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
            stable = (type(pre_value) is bool and type(post_value) is bool and
                      pre_value == post_value and pre_system.get("branch") == post_system.get("branch"))
            return {
                "genesis_context_observation": {"key": context.get("key"), "value": int(post_value) if type(post_value) is bool else None, "verified": stable, "prediction": context.get("value"), "matched": context.get("value") == int(post_value) if type(post_value) is bool and context.get("value") is not None else None},
                "article_xix_math_verified": math_verified,
                "article_xix_measurements_verified": False,
                "article_xix_measurements_status": "AMBIGUOUS",
                "article_xix_caller_claimed_verified": measurements_verified is True,
                "sequence_verified": expected == observed,
                "omega_to_alpha_verified": (
                    post.get("next_phase") == "RECEIVE"
                ),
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
            if isinstance(state.raw_post, Mapping):
                dialogue = state.raw_post.get("internal_dialogue", {})
                if isinstance(dialogue, Mapping):
                    self._speak_dialogue(dialogue)

        return self.kernel.run_cycle(
            observe=observe,
            predict=predict,
            propose=propose,
            plan=plan,
            is_protected=lambda _proposal: False,
            execute_internal=execute_internal,
            verify=verify,
            diff=lambda pre, post: {
                "sequence_delta": (
                    int(post["sequence"]) - int(pre["sequence"])
                ),
                "returned_to_receive": (
                    post.get("next_phase") == "RECEIVE"
                ),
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
                "authority_source": (
                    self.creator_authority.authority_source
                ),
                "math_status": "HYPOTHESIS_UNDER_TEST",
                "dialogue_status": "INTERNAL_DIALOGUE_NOT_EVIDENCE",
            },
        )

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
        age_seconds = (
            None
            if updated_at <= 0.0
            else max(0.0, time.time() - updated_at)
        )
        freshness_window = max(
            5.0,
            self.interval_seconds * 3.0,
        )

        running = (
            age_seconds is not None
            and age_seconds <= freshness_window
        )
        healthy = (
            running
            and state.get("last_cycle_status")
            == CycleStatus.COMPLETED.value
            and not state.get("contradictions")
        )

        state["heartbeat_running"] = running
        state["heartbeat_healthy"] = healthy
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
        return state

    def close(self) -> None:
        """Close the prediction and side-effect ledger connections."""
        self.predictions.close()
        self.side_effects.close()
