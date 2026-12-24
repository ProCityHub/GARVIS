"""GARVIS native runner ring (Ring 3) — ProCityHub / Adrien D. Thomas.

Multi-turn agent/tool loop under heartbeat governance. Self-contained:
no vendor SDK is imported and no vendor is named; any model body that
meets the local ``ModelBody`` protocol plugs in. Integration with the
types/providers rings happens later, behind these same plain dataclasses.

Canonical math (Adrien D. Thomas):
  phi = (1+sqrt(5))/2, alpha = 1/phi, beta = 1/phi^2, alpha+beta = 1
  Lattice Law  C = O * A^alpha * B^beta   (positive finite inputs)
  RSI          R' = R^beta * C^alpha      (verified heartbeat only)
  Heartbeat    RAW_PRE -> PREDICT -> ACT -> RAW_POST -> DIFF -> VERIFY -> LEARN

Every turn is one heartbeat beat. The prediction is frozen (hashed)
before the body acts. R moves only on VERIFIED; FAILED / AMBIGUOUS
beats leave R unchanged and the candidate is preserved on the shelf,
never learned. Tool errors are captured as data, never raised through
the loop. Guardrail hooks run on input and on output.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

PHI = (1 + math.sqrt(5)) / 2
ALPHA = 1 / PHI
BETA = 1 / PHI**2

VERIFIED = "VERIFIED"
FAILED = "FAILED"
AMBIGUOUS = "AMBIGUOUS"
_VERDICTS = (VERIFIED, FAILED, AMBIGUOUS)


def _positive(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("positive finite numeric value required")
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise ValueError("positive finite numeric value required")
    return v


def lattice_c(observer: float, actor: float, bridge: float) -> float:
    """C = O * A^alpha * B^beta. No epsilon floor; bad inputs raise."""
    o, a, b = _positive(observer), _positive(actor), _positive(bridge)
    return float(o * a**ALPHA * b**BETA)


def rsi_next(r_value: float, c_value: float) -> float:
    """R' = R^beta * C^alpha. Caller applies this on VERIFIED only."""
    return float(_positive(r_value) ** BETA * _positive(c_value) ** ALPHA)


# --------------------------------------------------------------------------
# Plain data crossing the body boundary (no SDK types)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    ok: bool
    output: str = ""
    error: str | None = None


@dataclass(frozen=True)
class BodyRequest:
    agent_name: str
    instructions: str
    input_text: str
    history: tuple[dict[str, str], ...] = ()
    tool_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class BodyResponse:
    output_text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    handoff_to: str | None = None


@runtime_checkable
class ModelBody(Protocol):
    """The only contract a model body must meet. Swap bodies freely."""

    name: str

    def respond(self, request: BodyRequest) -> BodyResponse: ...


@dataclass(frozen=True)
class Agent:
    """A named body with instructions, allowed tools, handoff targets."""

    name: str
    instructions: str
    body: ModelBody
    tool_names: tuple[str, ...] = ()
    handoff_targets: tuple[str, ...] = ()


# --------------------------------------------------------------------------
# Tool registry + dispatch with error capture
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Tool:
    name: str
    func: Callable[..., Any]
    description: str = ""


class ToolRegistry:
    """Named tools. Dispatch never raises: errors come back as data."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self, name: str, func: Callable[..., Any], description: str = ""
    ) -> Tool:
        if not name.strip():
            raise ValueError("tool name required")
        if name in self._tools:
            raise ValueError(f"tool already registered: {name!r}")
        tool = Tool(name=name, func=func, description=description)
        self._tools[name] = tool
        return tool

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def dispatch(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error=f"unknown tool: {call.name!r}",
            )
        try:
            result = tool.func(**dict(call.arguments))
        except Exception as exc:  # captured, not raised through the loop
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        return ToolResult(
            call_id=call.call_id, name=call.name, ok=True, output=str(result)
        )


# --------------------------------------------------------------------------
# Guardrail hooks (input / output)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    reason: str = ""
    replacement: str | None = None


# A hook returns a GuardrailDecision, or a plain bool (True = allowed).
GuardrailHook = Callable[[str, str], "GuardrailDecision | bool"]


def _run_guardrails(
    hooks: tuple[GuardrailHook, ...], text: str, agent_name: str
) -> GuardrailDecision:
    """First blocking hook wins; a replacement rewrites the text."""
    current = text
    for hook in hooks:
        decision = hook(current, agent_name)
        if isinstance(decision, bool):
            decision = GuardrailDecision(allowed=decision)
        if not decision.allowed:
            return GuardrailDecision(
                allowed=False,
                reason=decision.reason or "guardrail blocked",
                replacement=decision.replacement,
            )
        if decision.replacement is not None:
            current = decision.replacement
    return GuardrailDecision(allowed=True, replacement=current)


# --------------------------------------------------------------------------
# Heartbeat beat + frozen prediction
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FrozenPrediction:
    statement: str
    digest: str

    @classmethod
    def freeze(cls, statement: str) -> FrozenPrediction:
        if not statement.strip():
            raise ValueError("prediction statement required")
        digest = hashlib.sha256(statement.encode()).hexdigest()
        return cls(statement=statement, digest=digest)


@dataclass
class TurnBeat:
    """One turn = one heartbeat beat, all seven phases recorded."""

    turn: int
    agent_name: str
    raw_pre: str
    prediction: FrozenPrediction
    action_output: str
    raw_post: str
    diff: str
    verdict: str  # VERIFIED | FAILED | AMBIGUOUS
    c_value: float | None
    r_before: float
    r_after: float
    tool_results: tuple[ToolResult, ...] = ()
    handoff_to: str | None = None
    guardrail_note: str = ""


@dataclass
class RunResult:
    final_output: str
    status: str  # completed | max_turns | guardrail_blocked | handoff_failed
    last_agent: str
    beats: list[TurnBeat]
    candidate_shelf: list[TurnBeat]
    r_value: float
    history: list[dict[str, str]]


# Predictor: (turn, agent_name, input_text) -> statement frozen before ACT.
Predictor = Callable[[int, str, str], str]
# Verifier: (prediction statement, output text, tool results) -> verdict.
Verifier = Callable[[str, str, tuple[ToolResult, ...]], str]
# O/A/B supplier: (turn, agent_name) -> (observer, actor, bridge), positive.
OABSupplier = Callable[[int, str], tuple[float, float, float]]


def _default_predictor(turn: int, agent_name: str, input_text: str) -> str:
    return f"turn {turn}: agent {agent_name!r} responds to {input_text!r}"


def _default_verifier(
    _statement: str, output_text: str, tool_results: tuple[ToolResult, ...]
) -> str:
    if any(not r.ok for r in tool_results):
        return FAILED
    if tool_results or output_text.strip():
        return VERIFIED
    return AMBIGUOUS


# --------------------------------------------------------------------------
# The runner
# --------------------------------------------------------------------------

class NativeRunner:
    """Multi-turn loop: tools, handoffs, guardrails, heartbeat per turn.

    R is runner state and moves only on VERIFIED beats (RSI). FAILED /
    AMBIGUOUS candidates are preserved on ``candidate_shelf`` — kept for
    inspection, never learned from.
    """

    def __init__(
        self,
        agents: dict[str, Agent] | list[Agent],
        *,
        tools: ToolRegistry | None = None,
        max_turns: int = 10,
        r_value: float = 1.0,
        input_guardrails: tuple[GuardrailHook, ...] = (),
        output_guardrails: tuple[GuardrailHook, ...] = (),
        predictor: Predictor | None = None,
        verifier: Verifier | None = None,
        oab: OABSupplier | tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        if isinstance(agents, list):
            agents = {a.name: a for a in agents}
        if not agents:
            raise ValueError("at least one agent required")
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.agents: dict[str, Agent] = dict(agents)
        self.tools = tools if tools is not None else ToolRegistry()
        self.max_turns = max_turns
        self.r_value = _positive(r_value)
        self.input_guardrails = tuple(input_guardrails)
        self.output_guardrails = tuple(output_guardrails)
        self.predictor = predictor or _default_predictor
        self.verifier = verifier or _default_verifier
        self._oab = oab
        self.beats: list[TurnBeat] = []
        self.candidate_shelf: list[TurnBeat] = []

    def _oab_for(self, turn: int, agent_name: str) -> tuple[float, float, float]:
        if callable(self._oab):
            return self._oab(turn, agent_name)
        return self._oab

    def _record(self, beat: TurnBeat) -> None:
        self.beats.append(beat)
        if beat.verdict != VERIFIED:
            self.candidate_shelf.append(beat)  # preserved, never learned

    def run(self, start_agent: str, input_text: str) -> RunResult:
        if start_agent not in self.agents:
            raise ValueError(f"unknown start agent: {start_agent!r}")
        history: list[dict[str, str]] = [
            {"role": "user", "content": input_text}
        ]
        run_beats: list[TurnBeat] = []
        run_shelf: list[TurnBeat] = []
        agent_name = start_agent
        current_input = input_text
        final_output = ""
        status = "max_turns"

        for turn in range(1, self.max_turns + 1):
            agent = self.agents[agent_name]
            raw_pre = current_input

            # Guardrail: input hook, before PREDICT/ACT.
            in_decision = _run_guardrails(
                self.input_guardrails, raw_pre, agent_name
            )
            if not in_decision.allowed:
                beat = self._shelved_beat(
                    turn, agent_name, raw_pre,
                    action_output="",
                    raw_post="",
                    verdict=FAILED,
                    guardrail_note=f"input guardrail: {in_decision.reason}",
                )
                run_beats.append(beat)
                run_shelf.append(beat)
                final_output = in_decision.replacement or ""
                status = "guardrail_blocked"
                break
            guarded_input = (
                in_decision.replacement
                if in_decision.replacement is not None
                else raw_pre
            )

            # PREDICT: frozen (hashed) before the body acts.
            prediction = FrozenPrediction.freeze(
                self.predictor(turn, agent_name, guarded_input)
            )

            # ACT: the body responds; tool calls dispatch with capture.
            response = agent.body.respond(
                BodyRequest(
                    agent_name=agent_name,
                    instructions=agent.instructions,
                    input_text=guarded_input,
                    history=tuple(history),
                    tool_names=agent.tool_names or self.tools.names(),
                )
            )
            tool_results: tuple[ToolResult, ...] = ()
            if response.tool_calls:
                allowed = set(agent.tool_names) if agent.tool_names else None
                results = []
                for i, call in enumerate(response.tool_calls):
                    call = ToolCall(
                        name=call.name,
                        arguments=call.arguments,
                        call_id=call.call_id or f"turn{turn}-call{i}",
                    )
                    if allowed is not None and call.name not in allowed:
                        results.append(ToolResult(
                            call_id=call.call_id, name=call.name, ok=False,
                            error=f"tool not allowed for agent {agent_name!r}: "
                                  f"{call.name!r}",
                        ))
                    else:
                        results.append(self.tools.dispatch(call))
                tool_results = tuple(results)

            output_text = response.output_text
            guardrail_note = ""

            # Guardrail: output hook, before VERIFY/LEARN.
            out_decision = _run_guardrails(
                self.output_guardrails, output_text, agent_name
            )
            output_blocked = not out_decision.allowed
            if output_blocked:
                guardrail_note = f"output guardrail: {out_decision.reason}"
                output_text = out_decision.replacement or ""
            elif out_decision.replacement is not None:
                output_text = out_decision.replacement

            # RAW_POST + DIFF: what actually came back vs the prediction.
            if tool_results:
                raw_post = "; ".join(
                    f"{r.name}({'ok' if r.ok else 'error'}): "
                    f"{r.output if r.ok else r.error}"
                    for r in tool_results
                )
            else:
                raw_post = output_text
            diff = (
                f"predicted={prediction.statement!r} observed={raw_post!r}"
            )

            # VERIFY, then LEARN only if verified (RSI).
            if output_blocked:
                verdict = FAILED
            else:
                verdict = self.verifier(
                    prediction.statement, output_text, tool_results
                )
                if verdict not in _VERDICTS:
                    raise ValueError(f"unknown verdict {verdict!r}")
            r_before = self.r_value
            c_value: float | None = None
            if verdict == VERIFIED:
                observer, actor, bridge = self._oab_for(turn, agent_name)
                c_value = lattice_c(observer, actor, bridge)
                self.r_value = rsi_next(r_before, c_value)

            beat = TurnBeat(
                turn=turn,
                agent_name=agent_name,
                raw_pre=raw_pre,
                prediction=prediction,
                action_output=output_text,
                raw_post=raw_post,
                diff=diff,
                verdict=verdict,
                c_value=c_value,
                r_before=r_before,
                r_after=self.r_value,
                tool_results=tool_results,
                handoff_to=response.handoff_to,
                guardrail_note=guardrail_note,
            )
            self._record(beat)
            run_beats.append(beat)
            if verdict != VERIFIED:
                run_shelf.append(beat)

            history.append({"role": "assistant", "content": output_text})
            for r in tool_results:
                history.append({
                    "role": "tool",
                    "content": r.output if r.ok else f"error: {r.error}",
                })
            final_output = output_text

            if output_blocked:
                status = "guardrail_blocked"
                break

            # Handoff between named agents/bodies.
            if response.handoff_to is not None:
                target = response.handoff_to
                if (
                    target not in self.agents
                    or (agent.handoff_targets
                        and target not in agent.handoff_targets)
                ):
                    status = "handoff_failed"
                    break
                agent_name = target
                current_input = output_text or guarded_input
                history.append({
                    "role": "handoff",
                    "content": f"{agent.name} -> {target}",
                })
                continue

            # Tool results feed the next turn; otherwise we are done.
            if tool_results:
                current_input = raw_post
                continue
            status = "completed"
            break
        else:
            status = "max_turns"

        return RunResult(
            final_output=final_output,
            status=status,
            last_agent=agent_name,
            beats=run_beats,
            candidate_shelf=run_shelf,
            r_value=self.r_value,
            history=history,
        )

    def _shelved_beat(
        self,
        turn: int,
        agent_name: str,
        raw_pre: str,
        *,
        action_output: str,
        raw_post: str,
        verdict: str,
        guardrail_note: str,
    ) -> TurnBeat:
        """A beat stopped before ACT: prediction frozen, R untouched."""
        prediction = FrozenPrediction.freeze(
            self.predictor(turn, agent_name, raw_pre)
        )
        beat = TurnBeat(
            turn=turn,
            agent_name=agent_name,
            raw_pre=raw_pre,
            prediction=prediction,
            action_output=action_output,
            raw_post=raw_post,
            diff=f"predicted={prediction.statement!r} observed={raw_post!r}",
            verdict=verdict,
            c_value=None,
            r_before=self.r_value,
            r_after=self.r_value,
            guardrail_note=guardrail_note,
        )
        self._record(beat)
        return beat
