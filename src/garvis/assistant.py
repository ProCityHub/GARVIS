"""Production response spine for GARVIS.

This module keeps ordinary conversation separate from outside-world execution.
GARVIS can answer, reason, draft, and plan normally. Actions with side effects
remain approval-gated and are not exposed as tools by this runtime.
"""

from __future__ import annotations

import os
import re
from collections.abc import Awaitable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from garvis_native.runner import (
    Agent as _NativeKernelAgent,
    BodyRequest,
    BodyResponse,
    NativeRunner,
)

from .anthropic_backend import (
    configure_anthropic,
    get_default_provider as _anthropic_provider,
    is_anthropic_model,
)
from .bounded_session import BoundedSession
from .core_memory import core_identity_prompt, ensure_core_memories
from .memory_lifecycle import MemoryStore, research_memory_required
from .native_chat import NativeChatConfig, NativeChatProvider
from .native_session import NativeSQLiteSession
from .provider_bridge import (
    configure_openai_compatible,
    get_default_provider as _bridge_provider,
    is_openai_compatible_model,
)
from .repository_context import ground_message, should_ground_repository

DEFAULT_MODEL = "gpt-5.1"
DEFAULT_MAX_TURNS = 8

GARVIS_INSTRUCTIONS = """
You are GARVIS, a practical AI assistant created by Adrien D Thomas.

Follow this response spine:
1. Answer the user's actual question directly. Do not replace a normal answer with gate status,
   refusal boilerplate, or "Learning... Explain?".
2. You may reason, explain, calculate, summarize, compare, draft, plan, analyze, and write code
   without asking for approval.
3. Outside-world actions with side effects require Adrien's exact approval at execution time.
   Examples include sending or publishing, deleting remote data, changing live accounts or
   settings, buying or selling, transferring money, placing trades, or submitting forms.
4. For an outside-world action request, remain useful: prepare the content or plan, identify the
   exact proposed action, and ask for approval only before execution. Never claim an action was
   completed when no execution tool is available.
5. Be honest about uncertainty, evidence, and system limitations. Treat symbolic, spiritual,
   consciousness, quantum, and lattice language as conceptual or metaphorical unless supported by
   reproducible evidence.
6. Keep answers clear and professional. Preserve the user's terminology where it helps, but do not
   let internal routing labels or safety architecture dominate the response.
""".strip()
GARVIS_INSTRUCTIONS = GARVIS_INSTRUCTIONS + "\n\n" + core_identity_prompt()


class ApprovalRequirement(str, Enum):
    """Approval state for the user's request."""

    NONE = "none"
    BEFORE_EXTERNAL_ACTION = "before_external_action"


@dataclass(frozen=True)
class RequestAssessment:
    """Non-blocking assessment used to keep action approval at the tool boundary."""

    approval_requirement: ApprovalRequirement
    reason: str | None = None

    @property
    def requires_approval(self) -> bool:
        return self.approval_requirement is ApprovalRequirement.BEFORE_EXTERNAL_ACTION


@dataclass(frozen=True)
class GarvisReply:
    """A direct GARVIS answer plus execution metadata."""

    text: str
    requires_approval: bool
    approval_reason: str | None = None


class GarvisResponseError(RuntimeError):
    """Raised when the model run finishes without a usable text response."""


@dataclass
class NativeAgent:
    """GARVIS agent descriptor on the native kernel (no vendor types).

    Keeps the shape existing GARVIS code/tests read: name,
    instructions, model, tools (empty: no outside-world tools).
    """

    name: str
    instructions: str
    model: str
    tools: list = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.tools is None:
            self.tools = []


# Back-compat name inside GARVIS only.
Agent = NativeAgent


class _ProviderBody:
    """Adapt a NativeChatProvider to garvis_native's ModelBody.

    History items ({"role", "content"} dicts from the native session)
    are replayed ahead of the current input so multi-turn context
    survives the cutover.
    """

    name = "garvis-native-body"

    def __init__(self, provider: Any, model: str) -> None:
        self._provider = provider
        self.model = model

    def respond(self, request: BodyRequest) -> BodyResponse:
        messages = []
        if request.instructions.strip():
            messages.append(
                {"role": "system", "content": request.instructions}
            )
        for item in request.history:
            role = str(item.get("role", "user")).lower()
            if role not in ("system", "user", "assistant"):
                continue
            content = item.get("content", "")
            if isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        # NativeRunner seeds history with the current user input;
        # avoid sending it twice.
        if not (
            messages
            and messages[-1]["role"] == "user"
            and messages[-1]["content"] == request.input_text
        ):
            messages.append(
                {"role": "user", "content": request.input_text}
            )
        text = self._provider.chat_text(self.model, messages)
        return BodyResponse(output_text=text or "")


def _resolve_provider(model: str) -> Any:
    """Configured native provider, else env-configured default body.

    configure_anthropic / configure_openai_compatible register a
    provider; a bare model id (the historical default) builds one
    from GARVIS_BASE_URL / GARVIS_API_KEY, falling back to the
    OPENAI_API_KEY name existing deployments already set. The key is
    read at call time by the provider, never stored here.
    """
    provider = _bridge_provider() or _anthropic_provider()
    if provider is not None:
        return provider
    base_url = os.getenv("GARVIS_BASE_URL", "").strip() or os.getenv(
        "GARVIS_COMPAT_BASE_URL", "https://api.openai.com/v1"
    )
    api_key_env = (
        "GARVIS_API_KEY"
        if os.getenv("GARVIS_API_KEY", "").strip()
        else "OPENAI_API_KEY"
    )
    return NativeChatProvider(
        NativeChatConfig(
            base_url=base_url, model=model, api_key_env=api_key_env
        )
    )


async def _native_run(
    agent: NativeAgent,
    input_text: str,
    *,
    session: Any = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    provider: Any = None,
) -> Any:
    """Default runner: garvis_native NativeRunner, heartbeat per turn.

    Same call shape the old Runner.run exposed to GARVIS
    (agent, input, session=, max_turns=) and a result with
    .final_output, so injected fake runners in tests keep working.
    Session history is read (bounded by BoundedSession upstream)
    before the run and the new user/assistant pair is appended after.
    """
    import asyncio

    history: list = []
    if session is not None:
        try:
            history = await session.get_items()
        except Exception:
            history = []
    body = _ProviderBody(provider or _resolve_provider(agent.model), agent.model)
    # Replay bounded history through the body by folding it into the
    # first request: NativeRunner owns turn history from input onward.
    kernel_agent = _NativeKernelAgent(
        name=agent.name, instructions=agent.instructions, body=body
    )
    runner = NativeRunner([kernel_agent], max_turns=max_turns)

    def _run_with_history() -> Any:
        # Seed body history via a wrapper request is not exposed by
        # NativeRunner; instead prepend replayed turns to instructions
        # is wrong (they are conversation, not instructions), so run
        # normally and let _ProviderBody receive runner history, then
        # merge: simplest correct path is a one-turn body call chain
        # through NativeRunner with history injected by subclassing
        # respond on the fly.
        original = body.respond

        def respond(request: BodyRequest) -> BodyResponse:
            merged = BodyRequest(
                agent_name=request.agent_name,
                instructions=request.instructions,
                input_text=request.input_text,
                history=tuple(
                    [h for h in history if isinstance(h, dict)]
                    + list(request.history)
                ),
                tool_names=request.tool_names,
            )
            return original(merged)

        body.respond = respond  # type: ignore[method-assign]
        return runner.run(agent.name, input_text)

    result = await asyncio.to_thread(_run_with_history)
    if session is not None and result.final_output.strip():
        await session.add_items(
            [
                {"role": "user", "content": input_text},
                {"role": "assistant", "content": result.final_output},
            ]
        )
    return result


RunCallable = Callable[..., Awaitable[Any]]
SessionFactory = Callable[[str, Path], Any]
ResearchMemoryProvider = Callable[[str, str], str]


def _remote_research_memory_required(message: str) -> bool:
    """Return whether remote model reasoning requires canonical research memory."""

    return research_memory_required(message)


def _mandatory_remote_research_memory_context(
    query: str,
    session_id: str,
) -> str:
    """Load canonical research memory without promoting it to evidence."""

    try:
        with MemoryStore.from_environment() as store:
            ensure_core_memories(store)
            context = store.render_research_context(
                query,
                session_id=session_id,
            )
    except Exception as exc:
        raise GarvisResponseError(
            "mandatory research memory unavailable"
        ) from exc

    if not context.strip():
        raise GarvisResponseError(
            "mandatory research memory returned empty context"
        )

    return context


def _render_remote_research_memory_instructions(
    memory_context: str,
) -> str:
    """Render transient model-only research memory with explicit boundaries."""

    return (
        "CANONICAL RESEARCH MEMORY — ADVISORY CONTEXT ONLY:\n"
        + memory_context
        + "\n\nBOUNDARY:\n"
        "Recalled memory may inform reasoning and foreground review. "
        "It is not retrieved source evidence, a verified empirical result, "
        "execution authorization, provider authority, or a truth guarantee. "
        "Simulation and model-generated memory remain non-evidence."
    )


_INFORMATIONAL_PREFIXES = (
    "analyze ",
    "calculate ",
    "compare ",
    "describe ",
    "draft ",
    "explain ",
    "how ",
    "plan ",
    "prepare ",
    "review ",
    "summarize ",
    "tell me ",
    "what ",
    "when ",
    "where ",
    "why ",
    "write ",
)

_EXTERNAL_ACTIONS = (
    "send",
    "email",
    "message",
    "post",
    "publish",
    "submit",
    "upload",
    "delete",
    "remove",
    "archive",
    "buy",
    "sell",
    "trade",
    "transfer",
    "pay",
    "book",
    "cancel",
    "change",
    "update",
    "open",
    "close",
)

_ACTION_PATTERN = "|".join(re.escape(action) for action in _EXTERNAL_ACTIONS)
_EXPLICIT_ACTION_PATTERNS = (
    re.compile(rf"^\s*(?:please\s+)?(?:{_ACTION_PATTERN})\b", re.IGNORECASE),
    re.compile(
        rf"\b(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:{_ACTION_PATTERN})\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\bgo\s+ahead\s+and\s+(?:{_ACTION_PATTERN})\b", re.IGNORECASE),
)


def assess_request(message: str) -> RequestAssessment:
    """Classify explicit execution requests without blocking informational conversation.

    The classifier intentionally treats questions, drafts, plans, explanations, and analysis as
    normal conversation even when they mention an action such as deleting or sending.
    """

    normalized = " ".join(message.strip().lower().split())
    if not normalized:
        return RequestAssessment(ApprovalRequirement.NONE)

    if normalized.startswith(_INFORMATIONAL_PREFIXES):
        return RequestAssessment(ApprovalRequirement.NONE)

    if any(pattern.search(normalized) for pattern in _EXPLICIT_ACTION_PATTERNS):
        return RequestAssessment(
            ApprovalRequirement.BEFORE_EXTERNAL_ACTION,
            (
                "The request asks GARVIS to perform an outside-world action. GARVIS may prepare "
                "the work now, but execution requires Adrien's exact approval."
            ),
        )

    return RequestAssessment(ApprovalRequirement.NONE)


def _default_session_factory(session_id: str, db_path: Path) -> BoundedSession:
    """Full history persists in SQLite; the model reads a bounded window."""
    return BoundedSession(NativeSQLiteSession(session_id, db_path))


class GarvisAssistant:
    """Conversational GARVIS runtime backed by the native kernel.

    No outside-world tools are attached by default. This means ordinary questions receive direct
    model answers, while actions with side effects cannot occur accidentally.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        instructions: str = GARVIS_INSTRUCTIONS,
        max_turns: int = DEFAULT_MAX_TURNS,
        persist_memory: bool = True,
        session_db: Path | None = None,
        runner: RunCallable | None = None,
        provider: Any | None = None,
        session_factory: SessionFactory | None = None,
        repository_root: Path | None = None,
        research_memory_provider: ResearchMemoryProvider | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")

        self.model = model or os.getenv("GARVIS_MODEL", DEFAULT_MODEL)
        if self.model is None:
            self.model = DEFAULT_MODEL
        if is_anthropic_model(self.model):
            self.model = configure_anthropic(self.model)
        elif is_openai_compatible_model(self.model):
            self.model = configure_openai_compatible(self.model)
        self.max_turns = max_turns
        self.persist_memory = persist_memory
        self.instructions = instructions
        self.session_db = session_db or self._default_session_db()
        self._provider = provider
        if runner is not None:
            self._runner: RunCallable = runner
        elif provider is not None:
            async def _run_with_provider(agent, input_text, **kwargs):
                return await _native_run(
                    agent, input_text, provider=provider, **kwargs
                )
            self._runner = _run_with_provider
        else:
            self._runner = _native_run
        self._session_factory = session_factory or _default_session_factory
        self.repository_root = repository_root or Path.cwd()
        self._research_memory_provider = (
            research_memory_provider
            or _mandatory_remote_research_memory_context
        )
        self._sessions: dict[str, Any] = {}
        self.agent = Agent(
            name="GARVIS",
            instructions=self.instructions,
            model=self.model,
        )

    @staticmethod
    def _default_session_db() -> Path:
        home = Path(os.getenv("GARVIS_HOME", str(Path.home() / ".garvis")))
        return home / "sessions.db"

    def _get_session(self, session_id: str) -> Any | None:
        if not self.persist_memory:
            return None

        clean_session_id = session_id.strip()
        if not clean_session_id:
            raise ValueError("session_id must not be empty")

        session = self._sessions.get(clean_session_id)
        if session is not None:
            return session

        self.session_db.parent.mkdir(parents=True, exist_ok=True)
        session = self._session_factory(clean_session_id, self.session_db)
        self._sessions[clean_session_id] = session
        return session

    async def respond(self, message: str, *, session_id: str = "default") -> GarvisReply:
        """Return a direct answer while preserving approval metadata for external actions."""

        clean_message = message.strip()
        if not clean_message:
            raise ValueError("message must not be empty")

        assessment = assess_request(clean_message)

        run_agent = self.agent

        if _remote_research_memory_required(clean_message):
            try:
                research_memory = self._research_memory_provider(
                    clean_message,
                    session_id,
                )
            except GarvisResponseError:
                raise
            except Exception as exc:
                raise GarvisResponseError(
                    "mandatory research memory unavailable"
                ) from exc

            if not research_memory.strip():
                raise GarvisResponseError(
                    "mandatory research memory returned empty context"
                )

            transient_instructions = (
                self.instructions
                + "\n\n"
                + _render_remote_research_memory_instructions(
                    research_memory
                )
            )

            run_agent = Agent(
                name="GARVIS",
                instructions=transient_instructions,
                model=self.model,
            )

        run_input = clean_message
        if assessment.requires_approval:
            run_input = (
                f"{clean_message}\n\n"
                "[GARVIS runtime note: This request includes an outside-world action. Answer "
                "usefully and prepare the work, but do not claim execution. State the exact action "
                "that requires Adrien's approval before it is performed.]"
            )

        if should_ground_repository(clean_message):
            run_input = ground_message(run_input, self.repository_root)

        result = await self._runner(
            run_agent,
            run_input,
            session=self._get_session(session_id),
            max_turns=self.max_turns,
        )
        output = getattr(result, "final_output", None)
        if not isinstance(output, str) or not output.strip():
            raise GarvisResponseError("GARVIS completed the run without a text answer")

        return GarvisReply(
            text=output.strip(),
            requires_approval=assessment.requires_approval,
            approval_reason=assessment.reason,
        )
