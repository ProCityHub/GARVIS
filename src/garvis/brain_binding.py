"""Connect the existing Hypercube Brain to local heartbeat observations.

Only verified software-cycle outcomes train this binding. A brain assessment
is advisory and does not authorize repository repairs or external actions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Any, Callable, Mapping
from pathlib import Path
from uuid import uuid4

from .knowledge_map import investigate
from .knowledge_persistence import KnowledgeLedger

from garvis.claim_status import ClaimStatus
from hypercube_brain.core import ActionProposal, HypercubeBrainEngine, Observation


class HeartbeatBrainBinding:
    ACTION = "internal_system_observation"
    OUTCOME = "heartbeat_sequence_advanced_and_returned_to_receive"
    HISTORY_LIMIT = 89

    def __init__(self, checkpoint: Mapping[str, Any] | None = None) -> None:
        """Restore validated assessment and verified-outcome counters, if supplied."""
        self.engine = HypercubeBrainEngine()
        if checkpoint:
            if checkpoint.get("version") != 1:
                raise ValueError("unsupported heartbeat brain checkpoint")
            cycles = checkpoint["cycle_id"]
            successes = checkpoint["verified_cycles"]
            if (
                type(cycles) is not int or type(successes) is not int
                or not 0 <= successes <= cycles
            ):
                raise ValueError("invalid heartbeat brain counters")
            self.engine.cycle_id = cycles
            if successes:
                self.engine.effects[self.ACTION] = Counter({self.OUTCOME: successes})
                self.engine.plasticity[f"{self.ACTION}->{self.OUTCOME}"] = min(
                    1.0, 0.5 + 0.08 * successes
                )

    def assess(self, system: Mapping[str, Any]) -> dict[str, Any]:
        """Return an advisory assessment from a single repository evidence source."""
        # One Git observation is one source. Repeated heartbeats must not be
        # counted as independent corroboration or verification of the whole repo.
        available = system.get("repository_available") is True
        result = self.engine.heartbeat(
            claim="The configured local repository is available for observation.",
            observations=[Observation(
                content="repository_available=" + str(available),
                source="heartbeat.observe_system.git",
                independent_group="local_repository",
                contradicts=not available,
            )],
            action=ActionProposal(name=self.ACTION),
        )
        self._trim()
        payload = asdict(result)
        payload["truth_state"] = result.truth_state.value
        payload["action_decision"] = result.action_decision.value
        payload["warnings"] = list(result.warnings)
        payload["external_action_allowed"] = False
        payload["math_status"] = ClaimStatus.HYPOTHESIS_UNDER_TEST.value
        return payload

    def investigate_source(self, root: Path, origin: str, target: str,
                           expected: dict[str, str]) -> dict[str, Any]:
        """Explicit offline source investigation; no automatic execution or RSI update."""
        return investigate(root, origin, target, expected)

    def investigate_and_preserve(self, root: Path, origin: str, target: str,
                                 expected: dict[str, str], ledger_path: Path) -> dict[str, Any]:
        """Explicit caller-selected offline investigation and evidence persistence."""
        report = self.investigate_source(root, origin, target, expected)
        digest = KnowledgeLedger(ledger_path).record(report)
        return {"report": report, "evidence_sha256": digest}

    def recover_knowledge_evidence(self, ledger_path: Path) -> list[dict]:
        """Read evidence without replaying actions or applying learning."""
        return KnowledgeLedger(ledger_path).recover()

    def run_offline_research(self, kernel, root: Path, seed: str,
                             pins: dict[str, str], ledger_path: Path, *, max_steps: int = 8) -> dict[str, Any]:
        """Run bounded source research through the existing heartbeat kernel."""
        from .brain_research import run_research
        return run_research(self, kernel, root, seed, pins, ledger_path, max_steps=max_steps)

    def run_exploration(
        self, initial: Any, transition: Callable[[Any], Any], ledger_path: Path,
        *, steps: int, source: str, describe: Callable[[Any], str] | None = None,
    ) -> dict[str, Any]:
        """Persist prediction-free local model outcomes without training the brain.

        The caller supplies a trusted local function, source, and finite budget.
        This is separate from the verification heartbeat and operational RSI.
        """
        from .exploration import explore

        if not isinstance(source, str) or not source.strip():
            raise ValueError("exploration model source is required")
        ledger = KnowledgeLedger(ledger_path)
        run_id = uuid4().hex

        def record(event: dict[str, Any]) -> None:
            ledger.record({"exploration_id": run_id, "source": source,
                           "scope": "LOCAL_MODEL_EXPLORATION", "event": event})

        result = explore(initial, transition, steps=steps, record=record, describe=describe)
        return {**result, "exploration_id": run_id}

    def run_codegen_model(self, source: Path, ledger_path: Path, *, steps: int = 1) -> dict[str, Any]:
        """Connect the reviewed historical Codegen model to candidate evidence."""
        from .codegen_bridge import run_codegen_model
        return run_codegen_model(source, ledger_path, steps=steps)

    def learn_verified_cycle(self) -> None:
        """Record one caller-verified internal outcome and bound memory history."""
        self.engine.learn_action_effect(
            action=self.ACTION, observed_outcome=self.OUTCOME, verified=True
        )
        self._trim()

    def _trim(self) -> None:
        """Keep only the configured number of recent episodes and events."""
        del self.engine.episodes[:-self.HISTORY_LIMIT]
        del self.engine.events[:-self.HISTORY_LIMIT]

    def checkpoint(self) -> dict[str, Any]:
        """Return versioned counters sufficient to reconstruct narrow outcome memory."""
        return {
            "version": 1,
            "cycle_id": self.engine.cycle_id,
            "verified_cycles": self.engine.effects.get(self.ACTION, {}).get(self.OUTCOME, 0),
        }
