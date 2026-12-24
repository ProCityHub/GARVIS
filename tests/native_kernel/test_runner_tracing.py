"""Ring 3 (runner) + Ring 4 (tracing) tests — GARVIS native kernel.

Run from ~/workspace/garvis_native_kernel:
    python3 -m unittest tests.test_runner_tracing -v
"""
from __future__ import annotations

import hashlib
import json
import math
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from garvis_native.runner import (
    ALPHA,
    BETA,
    PHI,
    Agent,
    BodyRequest,
    BodyResponse,
    FrozenPrediction,
    GuardrailDecision,
    NativeRunner,
    ToolCall,
    ToolRegistry,
    lattice_c,
)
from garvis_native.tracing import GENESIS_HASH, Ledger


def _find_package_dir() -> Path:
    """Locate the garvis_native package in either repo layout.

    Local slice:  <root>/garvis_native/        with tests/ beside it.
    CI (PR #202): <root>/src/garvis_native/    with tests/native_kernel/.
    The repo root is the first parent holding src/garvis, src/garvis_native,
    or a bare garvis_native package.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if not (
            (parent / "src" / "garvis").is_dir()
            or (parent / "garvis_native").is_dir()
            or (parent / "src" / "garvis_native").is_dir()
        ):
            continue
        for candidate in (
            parent / "src" / "garvis_native",
            parent / "garvis_native",
        ):
            if (candidate / "runner.py").is_file():
                return candidate
    raise AssertionError(
        f"garvis_native package not found above {here}; "
        f"searched parents: {[str(p) for p in here.parents]}"
    )


class ScriptedBody:
    """Deterministic body: replays queued responses, records requests."""

    def __init__(self, name: str, responses: list[BodyResponse]) -> None:
        self.name = name
        self._responses = list(responses)
        self.requests: list[BodyRequest] = []

    def respond(self, request: BodyRequest) -> BodyResponse:
        self.requests.append(request)
        if self._responses:
            return self._responses.pop(0)
        return BodyResponse(output_text="done")


def one_agent_runner(body, **kwargs) -> NativeRunner:
    return NativeRunner(
        [Agent(name="main", instructions="be exact", body=body)], **kwargs
    )


class CanonicalMathTest(unittest.TestCase):
    def test_phi_identities(self):
        self.assertAlmostEqual(PHI, (1 + math.sqrt(5)) / 2)
        self.assertAlmostEqual(ALPHA + BETA, 1.0)
        self.assertAlmostEqual(ALPHA, 1 / PHI)
        self.assertAlmostEqual(BETA, 1 / PHI**2)

    def test_diagonal_lattice_is_k_squared(self):
        for k in (0.5, 1.0, 2.0, 3.7):
            self.assertAlmostEqual(lattice_c(k, k, k), k * k)

    def test_lattice_rejects_bad_inputs(self):
        for bad in (0, -1, float("inf"), float("nan"), True, "2"):
            with self.assertRaises(ValueError):
                lattice_c(bad, 1.0, 1.0)  # type: ignore[arg-type]


class RunnerLoopTest(unittest.TestCase):
    def test_single_turn_completed_and_verified_moves_r(self):
        body = ScriptedBody("b", [BodyResponse(output_text="answer")])
        runner = one_agent_runner(body, oab=(2.0, 2.0, 2.0))
        result = runner.run("main", "question")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_output, "answer")
        self.assertEqual(len(result.beats), 1)
        beat = result.beats[0]
        self.assertEqual(beat.verdict, "VERIFIED")
        assert beat.c_value is not None
        self.assertAlmostEqual(beat.c_value, 4.0)
        # RSI: R' = R^beta * C^alpha, R=1 -> 4^alpha
        self.assertAlmostEqual(result.r_value, 4.0**ALPHA)
        self.assertEqual(result.candidate_shelf, [])

    def test_prediction_frozen_hashed_before_act(self):
        seen = {}

        class CheckingBody:
            name = "checker"

            def respond(self, request):
                seen["input"] = request.input_text
                return BodyResponse(output_text="ok")

        runner = one_agent_runner(
            CheckingBody(),
            predictor=lambda turn, agent, text: f"predict {text}",
        )
        result = runner.run("main", "hello")
        beat = result.beats[0]
        self.assertEqual(beat.prediction.statement, "predict hello")
        self.assertEqual(
            beat.prediction.digest,
            hashlib.sha256(b"predict hello").hexdigest(),
        )
        with self.assertRaises(ValueError):
            FrozenPrediction.freeze("   ")

    def test_multi_turn_tool_loop_feeds_results_back(self):
        tools = ToolRegistry()
        tools.register("double", lambda n: n * 2, "double a number")
        body = ScriptedBody("b", [
            BodyResponse(tool_calls=(ToolCall("double", {"n": 21}),)),
            BodyResponse(output_text="the answer is 42"),
        ])
        runner = NativeRunner(
            [Agent("main", "use tools", body, tool_names=("double",))],
            tools=tools, oab=(2.0, 2.0, 2.0),
        )
        result = runner.run("main", "double 21")
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(result.beats), 2)
        self.assertTrue(result.beats[0].tool_results[0].ok)
        self.assertEqual(result.beats[0].tool_results[0].output, "42")
        # Second turn saw the tool result as its input.
        self.assertIn("42", body.requests[1].input_text)
        self.assertEqual(result.final_output, "the answer is 42")

    def test_tool_error_captured_not_raised_and_shelved(self):
        tools = ToolRegistry()

        def boom():
            raise RuntimeError("kaput")

        tools.register("boom", boom)
        body = ScriptedBody("b", [
            BodyResponse(tool_calls=(ToolCall("boom"),)),
            BodyResponse(output_text="recovered"),
        ])
        runner = one_agent_runner(body, tools=tools, oab=(2.0, 2.0, 2.0))
        result = runner.run("main", "go")
        first = result.beats[0]
        self.assertFalse(first.tool_results[0].ok)
        self.assertIn("RuntimeError: kaput", first.tool_results[0].error or "")
        self.assertEqual(first.verdict, "FAILED")
        self.assertEqual(first.r_before, first.r_after)  # R untouched
        self.assertIn(first, result.candidate_shelf)     # preserved
        self.assertEqual(result.status, "completed")

    def test_unknown_and_disallowed_tools_captured(self):
        tools = ToolRegistry()
        tools.register("allowed", lambda: "yes")
        body = ScriptedBody("b", [
            BodyResponse(tool_calls=(
                ToolCall("missing"), ToolCall("allowed"),
            )),
            BodyResponse(output_text="end"),
        ])
        # Agent restricted to a different tool: both calls must fail soft.
        runner = NativeRunner(
            [Agent("main", "x", body, tool_names=("other",))], tools=tools
        )
        result = runner.run("main", "go")
        errors = [r.error for r in result.beats[0].tool_results]
        self.assertTrue(all(e for e in errors))
        self.assertEqual(result.beats[0].verdict, "FAILED")

        registry = ToolRegistry()
        unknown = registry.dispatch(ToolCall("nope"))
        self.assertFalse(unknown.ok)
        self.assertIn("unknown tool", unknown.error or "")
        with self.assertRaises(ValueError):
            tools.register("allowed", lambda: "dup")

    def test_max_turns_stops_loop(self):
        body = ScriptedBody("b", [
            BodyResponse(tool_calls=(ToolCall("tick"),)) for _ in range(10)
        ])
        tools = ToolRegistry()
        tools.register("tick", lambda: "tock")
        runner = one_agent_runner(body, tools=tools, max_turns=3)
        result = runner.run("main", "loop")
        self.assertEqual(result.status, "max_turns")
        self.assertEqual(len(result.beats), 3)

    def test_handoff_between_named_agents(self):
        first = ScriptedBody("first-body", [
            BodyResponse(output_text="passing to second",
                         handoff_to="second"),
        ])
        second = ScriptedBody("second-body", [
            BodyResponse(output_text="second handled it"),
        ])
        runner = NativeRunner([
            Agent("first", "triage", first, handoff_targets=("second",)),
            Agent("second", "resolve", second),
        ])
        result = runner.run("first", "help")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.last_agent, "second")
        self.assertEqual(result.final_output, "second handled it")
        self.assertEqual([b.agent_name for b in result.beats],
                         ["first", "second"])
        self.assertEqual(result.beats[0].handoff_to, "second")
        self.assertEqual(second.requests[0].input_text, "passing to second")

    def test_handoff_to_unknown_agent_fails_soft(self):
        body = ScriptedBody("b", [
            BodyResponse(output_text="bye", handoff_to="ghost"),
        ])
        runner = one_agent_runner(body)
        result = runner.run("main", "go")
        self.assertEqual(result.status, "handoff_failed")
        self.assertEqual(len(result.beats), 1)

    def test_input_guardrail_blocks_and_shelves(self):
        body = ScriptedBody("b", [BodyResponse(output_text="never")])
        runner = one_agent_runner(
            body,
            input_guardrails=(
                lambda text, agent: GuardrailDecision(
                    allowed="secret" not in text,
                    reason="secret in input",
                    replacement="blocked",
                ),
            ),
        )
        result = runner.run("main", "the secret plan")
        self.assertEqual(result.status, "guardrail_blocked")
        self.assertEqual(result.final_output, "blocked")
        self.assertEqual(body.requests, [])  # body never acted
        beat = result.beats[0]
        self.assertEqual(beat.verdict, "FAILED")
        self.assertEqual(beat.r_before, beat.r_after)
        self.assertIn(beat, result.candidate_shelf)
        self.assertIn("input guardrail", beat.guardrail_note)

    def test_output_guardrail_blocks_and_replacement(self):
        body = ScriptedBody("b", [BodyResponse(output_text="raw secret")])
        runner = one_agent_runner(
            body,
            output_guardrails=(
                lambda text, agent: GuardrailDecision(
                    allowed="secret" not in text,
                    reason="secret in output",
                    replacement="[redacted]",
                ),
            ),
            oab=(2.0, 2.0, 2.0),
        )
        result = runner.run("main", "go")
        self.assertEqual(result.status, "guardrail_blocked")
        self.assertEqual(result.final_output, "[redacted]")
        self.assertEqual(result.beats[0].verdict, "FAILED")
        self.assertEqual(result.r_value, 1.0)  # never learned

    def test_guardrail_replacement_rewrites_allowed_text(self):
        body = ScriptedBody("b", [BodyResponse(output_text="ok")])
        runner = one_agent_runner(
            body,
            input_guardrails=(
                lambda text, agent: GuardrailDecision(
                    allowed=True, replacement=text.upper()
                ),
            ),
        )
        result = runner.run("main", "quiet")
        self.assertEqual(body.requests[0].input_text, "QUIET")
        self.assertEqual(result.status, "completed")

    def test_ambiguous_beat_shelved_r_unchanged(self):
        body = ScriptedBody("b", [BodyResponse(output_text="")])
        runner = one_agent_runner(body, oab=(2.0, 2.0, 2.0))
        result = runner.run("main", "go")
        beat = result.beats[0]
        self.assertEqual(beat.verdict, "AMBIGUOUS")
        self.assertIsNone(beat.c_value)
        self.assertEqual(result.r_value, 1.0)
        self.assertEqual(result.candidate_shelf, [beat])
        self.assertEqual(runner.candidate_shelf, [beat])  # preserved

    def test_custom_verifier_and_oab_supplier(self):
        body = ScriptedBody("b", [BodyResponse(output_text="maybe")])
        runner = one_agent_runner(
            body,
            verifier=lambda stmt, out, tools: "AMBIGUOUS",
            oab=lambda turn, agent: (3.0, 3.0, 3.0),
        )
        result = runner.run("main", "go")
        self.assertEqual(result.beats[0].verdict, "AMBIGUOUS")
        with self.assertRaises(ValueError):
            one_agent_runner(
                ScriptedBody("b", [BodyResponse(output_text="x")]),
                verifier=lambda stmt, out, tools: "SORT_OF",
            ).run("main", "go")

    def test_rsi_moves_only_on_verified_across_turns(self):
        tools = ToolRegistry()
        tools.register("tick", lambda: "tock")
        body = ScriptedBody("b", [
            BodyResponse(tool_calls=(ToolCall("tick"),)),   # VERIFIED
            BodyResponse(tool_calls=(ToolCall("missing"),)),  # FAILED
            BodyResponse(output_text="final"),               # VERIFIED
        ])
        runner = one_agent_runner(body, tools=tools, oab=(2.0, 2.0, 2.0))
        result = runner.run("main", "go")
        r1 = 4.0**ALPHA
        self.assertAlmostEqual(result.beats[0].r_after, r1)
        self.assertAlmostEqual(result.beats[1].r_after, r1)  # failed: held
        self.assertAlmostEqual(result.r_value, r1**BETA * 4.0**ALPHA)
        self.assertEqual(len(result.candidate_shelf), 1)

    def test_unknown_start_agent_raises(self):
        runner = one_agent_runner(ScriptedBody("b", []))
        with self.assertRaises(ValueError):
            runner.run("ghost", "go")


def ticking_clock():
    counter = {"n": 0}

    def clock() -> str:
        counter["n"] += 1
        return f"2026-12-23T00:00:{counter['n']:02d}+00:00"

    return clock


class LedgerTest(unittest.TestCase):
    def make_ledger(self) -> Ledger:
        ledger = Ledger(clock=ticking_clock())
        self.root = ledger.append(
            kind="heartbeat", origin="garvis-native",
            payload={"verdict": "VERIFIED", "c": 4.0},
        )
        self.child = ledger.append(
            kind="heartbeat", origin="garvis-native",
            payload={"verdict": "FAILED"},
            parent_ids=(self.root.entry_id,),
        )
        self.grandchild = ledger.append(
            kind="note", origin="adrien-review",
            payload={"text": "checked"},
            parent_ids=(self.child.entry_id,),
        )
        return ledger

    def test_append_provenance_and_chain(self):
        ledger = self.make_ledger()
        self.assertEqual(len(ledger), 3)
        self.assertEqual(self.root.prev_hash, GENESIS_HASH)
        self.assertEqual(self.child.prev_hash, self.root.entry_hash)
        self.assertEqual(self.child.parent_ids, (self.root.entry_id,))
        self.assertEqual(self.root.origin, "garvis-native")
        self.assertTrue(self.root.timestamp.endswith(":01+00:00"))
        self.assertTrue(ledger.verify_chain())
        ok, errors = ledger.verify()
        self.assertTrue(ok)
        self.assertEqual(errors, [])

    def test_append_validation(self):
        ledger = Ledger(clock=ticking_clock())
        with self.assertRaises(ValueError):
            ledger.append(kind="", origin="x")
        with self.assertRaises(ValueError):
            ledger.append(kind="note", origin="")
        with self.assertRaises(ValueError):
            ledger.append(kind="note", origin="x", parent_ids=("e9999-nope",))
        with self.assertRaises(ValueError):
            ledger.append(kind="note", origin="x", payload={"bad": object()})

    def test_genealogy_queries(self):
        ledger = self.make_ledger()
        self.assertEqual(
            [e.entry_id for e in ledger.ancestors(self.grandchild.entry_id)],
            [self.root.entry_id, self.child.entry_id],
        )
        self.assertEqual(
            [e.entry_id for e in ledger.descendants(self.root.entry_id)],
            [self.child.entry_id, self.grandchild.entry_id],
        )
        self.assertEqual(
            [e.entry_id for e in ledger.children(self.root.entry_id)],
            [self.child.entry_id],
        )
        self.assertEqual([e.entry_id for e in ledger.roots()],
                         [self.root.entry_id])
        with self.assertRaises(ValueError):
            ledger.ancestors("e9999-nope")

    def test_copy_and_echo_not_independent_evidence(self):
        ledger = self.make_ledger()
        before = ledger.evidence_count()
        copy_entry = ledger.mark_copy(self.root.entry_id, origin="mirror")
        echo_entry = ledger.mark_echo(self.root.entry_id, origin="mirror")
        for entry in (copy_entry, echo_entry):
            self.assertFalse(entry.independent_evidence)
            self.assertEqual(entry.derived_from, self.root.entry_id)
            self.assertEqual(entry.payload, self.root.payload)
        self.assertEqual(ledger.evidence_count(), before)
        self.assertNotIn(
            copy_entry, ledger.independent_evidence_entries()
        )
        # Even a caller asking for independence on a derived entry loses.
        forced = ledger.append(
            kind="note", origin="mirror", payload={"x": 1},
            derived_from=self.root.entry_id, independent_evidence=True,
        )
        self.assertFalse(forced.independent_evidence)
        self.assertEqual(ledger.evidence_count(), before)
        # Copies still show in genealogy.
        self.assertIn(copy_entry, ledger.descendants(self.root.entry_id))
        self.assertIn(self.root, ledger.ancestors(copy_entry.entry_id))

    def test_payload_is_copied_on_append(self):
        ledger = Ledger(clock=ticking_clock())
        payload = {"nested": {"n": 1}}
        entry = ledger.append(kind="note", origin="x", payload=payload)
        payload["nested"]["n"] = 999
        self.assertEqual(entry.payload["nested"]["n"], 1)
        self.assertTrue(ledger.verify_chain())

    def test_json_roundtrip(self):
        ledger = self.make_ledger()
        ledger.mark_copy(self.root.entry_id, origin="mirror")
        text = ledger.export_json()
        restored = Ledger.import_json(text, clock=ticking_clock())
        self.assertEqual(len(restored), len(ledger))
        self.assertEqual(
            [e.entry_id for e in restored.entries],
            [e.entry_id for e in ledger.entries],
        )
        self.assertEqual(
            [e.to_dict() for e in restored.entries],
            [e.to_dict() for e in ledger.entries],
        )
        self.assertTrue(restored.verify_chain())
        self.assertEqual(restored.evidence_count(), ledger.evidence_count())
        # Appending after import continues the same chain.
        nxt = restored.append(kind="note", origin="x", payload={"after": True})
        self.assertEqual(nxt.prev_hash, ledger.entries[-1].entry_hash)
        self.assertTrue(restored.verify_chain())

    def test_tamper_in_export_detected_on_import(self):
        ledger = self.make_ledger()
        data = json.loads(ledger.export_json())
        data["entries"][0]["payload"]["c"] = 999.0  # rewrite history
        with self.assertRaises(ValueError):
            Ledger.import_json(json.dumps(data))

    def test_tamper_of_origin_or_link_detected(self):
        ledger = self.make_ledger()
        for mutate in (
            lambda d: d["entries"][1].update(origin="someone-else"),
            lambda d: d["entries"][1].update(prev_hash=GENESIS_HASH),
            lambda d: d["entries"][0].update(independent_evidence=False),
            lambda d: d["entries"].pop(0),
        ):
            data = json.loads(ledger.export_json())
            mutate(data)
            with self.assertRaises(ValueError):
                Ledger.import_json(json.dumps(data))

    def test_copy_marked_independent_in_export_rejected(self):
        ledger = self.make_ledger()
        ledger.mark_echo(self.root.entry_id, origin="mirror")
        data = json.loads(ledger.export_json())
        data["entries"][-1]["independent_evidence"] = True
        with self.assertRaises(ValueError):
            Ledger.import_json(json.dumps(data))

    def test_in_memory_tamper_detected_by_verify(self):
        ledger = self.make_ledger()
        entry = ledger.entries[1]
        object.__setattr__(entry, "payload", {"verdict": "VERIFIED"})
        ok, errors = ledger.verify()
        self.assertFalse(ok)
        self.assertTrue(any("tamper" in e for e in errors))
        self.assertFalse(ledger.verify_chain())

    def test_entries_are_immutable_and_append_only(self):
        ledger = self.make_ledger()
        field = "origin"
        with self.assertRaises(FrozenInstanceError):
            setattr(ledger.entries[0], field, "rewritten")  # frozen dataclass
        self.assertIsInstance(ledger.entries, tuple)
        self.assertFalse(hasattr(ledger, "delete"))
        self.assertFalse(hasattr(ledger, "update"))


class NoVendorTest(unittest.TestCase):
    def test_no_vendor_imports_or_naming_in_ring_files(self):
        package_dir = _find_package_dir()
        files = [
            package_dir / "runner.py",
            package_dir / "tracing.py",
            Path(__file__).resolve(),
        ]
        for path in files:
            self.assertTrue(path.is_file(), f"missing ring file: {path}")
        banned = ["open" + "ai", "clau" + "de", "anthro" + "pic"]
        for path in files:
            text = path.read_text().lower()
            for word in banned:
                self.assertNotIn(word, text, f"{word} found in {path}")


if __name__ == "__main__":
    unittest.main()
