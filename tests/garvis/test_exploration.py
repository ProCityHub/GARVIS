"""Exploration records outcomes before language; does not claim verification."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from garvis.brain_binding import HeartbeatBrainBinding
from garvis.exploration import explore
from garvis.knowledge_persistence import KnowledgeLedger


class ExplorationTests(unittest.TestCase):
    def test_brain_binding_persists_without_verified_learning(self):
        brain = HeartbeatBrainBinding()
        before = brain.checkpoint()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "exploration.sqlite"
            result = brain.run_exploration(
                2, lambda value: value * value, path,
                steps=2, source="synthetic square-map fixture",
            )
            records = KnowledgeLedger(path).recover()
            self.assertEqual(result["final_state"], 16)
            self.assertEqual(len(records), 4)
            self.assertTrue(all(row["exploration_id"] == result["exploration_id"]
                                for row in records))
            self.assertEqual(records[-1]["event"]["stage"], "FINAL")
        self.assertEqual(brain.checkpoint(), before)

    def test_propagation_before_language(self):
        events: list[dict[str, Any]] = []

        def describe(state):
            self.assertEqual(events[-1]["stage"], "FINAL")
            self.assertEqual(state, {"value": 8})
            state["value"] = 99
            return "Three model steps completed."

        result = explore({"value": 1}, lambda s: {"value": s["value"] * 2},
                         steps=3, record=events.append, describe=describe)
        self.assertEqual(result["final_state"], {"value": 8})
        self.assertEqual(events[0]["state"], {"value": 1})
        self.assertFalse(result["operational_rsi_updated"])
        self.assertFalse(result["prediction_required"])

    def test_failed_transition_preserves_original(self):
        events: list[dict[str, Any]] = []

        def transition(state):
            state["value"] = 99
            raise ValueError("model undefined")

        result = explore({"value": 1}, transition, steps=2, record=events.append)
        self.assertEqual(result["steps_completed"], 0)
        self.assertEqual(result["final_state"], {"value": 1})
        self.assertEqual(events[1]["stage"], "INTERRUPTED")

    def test_nonfinite_candidate_is_not_silently_replaced(self):
        events: list[dict[str, Any]] = []
        result = explore(1, lambda _: float("nan"), steps=1, record=events.append)
        self.assertEqual(result["error"], "ValueError")
        self.assertEqual(result["final_state"], 1)


if __name__ == "__main__":
    unittest.main()
