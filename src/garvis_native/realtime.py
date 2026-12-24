"""GARVIS native realtime interfaces — ProCityHub / Adrien D. Thomas.

Ring 5: a vendor-neutral realtime session/event protocol plus an
in-memory loopback session for offline development and tests.

No vendor SDK, socket, or audio device is involved here. A real
transport (WebSocket, WebRTC, local IPC, ...) plugs in behind
``RealtimeSession`` later; the event shapes below are the contract it
must honour. This module is new GARVIS-native code.

Canonical math (Adrien D. Thomas), for reference where session state is
scored by the kernel: phi = (1+sqrt(5))/2, alpha = 1/phi,
beta = 1/phi^2, Lattice Law C = O * A^alpha * B^beta.
"""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol, runtime_checkable


class SessionState(Enum):
    """Lifecycle of a realtime session. Transitions are one-way."""

    NEW = "new"
    OPEN = "open"
    CLOSED = "closed"


@dataclass(frozen=True)
class RealtimeEvent:
    """One immutable realtime event: a type tag plus JSON-able data.

    ``sequence`` is assigned by the session that accepts the event;
    events constructed by callers leave it at ``-1`` (unassigned).
    """

    type: str
    data: Mapping[str, Any] = field(default_factory=dict)
    sequence: int = -1

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or not self.type.strip():
            raise ValueError("event type must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise ValueError("event data must be a mapping")
        # Freeze a plain-dict copy so later caller mutation cannot
        # rewrite history, and prove the payload is JSON-serializable
        # (every real transport will need that).
        copied = dict(self.data)
        try:
            json.dumps(copied)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"event data must be JSON-serializable: {exc}") from exc
        object.__setattr__(self, "data", copied)

    def with_sequence(self, sequence: int) -> RealtimeEvent:
        return RealtimeEvent(type=self.type, data=dict(self.data), sequence=sequence)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "data": dict(self.data), "sequence": self.sequence}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RealtimeEvent:
        if not isinstance(payload, Mapping) or "type" not in payload:
            raise ValueError("event payload must be a mapping with a 'type' key")
        return cls(
            type=payload["type"],
            data=payload.get("data") or {},
            sequence=int(payload.get("sequence", -1)),
        )


# Convenience constructors for the common event shapes. The protocol is
# open: any non-empty type string is valid, these just fix spellings.
def session_update(instructions: str = "", modalities: Iterable[str] = ("text",)) -> RealtimeEvent:
    return RealtimeEvent(
        "session.update",
        {"instructions": instructions, "modalities": list(modalities)},
    )


def input_text(text: str) -> RealtimeEvent:
    if not text.strip():
        raise ValueError("input text must be non-empty")
    return RealtimeEvent("input.text", {"text": text})


def response_text(text: str, *, final: bool = True) -> RealtimeEvent:
    return RealtimeEvent("response.text", {"text": text, "final": final})


def error_event(message: str, *, code: str = "error") -> RealtimeEvent:
    return RealtimeEvent("error", {"code": code, "message": message})


@dataclass(frozen=True)
class RealtimeConfig:
    """Session configuration, independent of any transport."""

    instructions: str = ""
    modalities: tuple[str, ...] = ("text",)
    voice: str | None = None

    def __post_init__(self) -> None:
        if not self.modalities:
            raise ValueError("at least one modality is required")
        for modality in self.modalities:
            if modality not in ("text", "audio"):
                raise ValueError(f"unknown modality {modality!r}; expected 'text' or 'audio'")


# A handler receives one client event and returns zero or more server
# events (or None for no reply). This is where a model body plugs in.
EventHandler = Callable[[RealtimeEvent], "Iterable[RealtimeEvent] | RealtimeEvent | None"]


@runtime_checkable
class RealtimeSession(Protocol):
    """The contract every realtime transport must meet.

    Synchronous by design in this ring: it keeps the protocol testable
    offline with no event loop. An async adapter can wrap the same
    event shapes without changing them.
    """

    @property
    def state(self) -> SessionState: ...

    def open(self) -> None: ...

    def send(self, event: RealtimeEvent) -> RealtimeEvent: ...

    def receive(self) -> RealtimeEvent | None: ...

    def close(self) -> None: ...


class LoopbackSession:
    """In-memory session: client events go to ``handler``, its replies
    queue up for ``receive()``. No network, no vendor, deterministic.

    With no handler, the loopback echoes ``input.text`` back as
    ``response.text`` and acknowledges ``session.update`` — enough to
    prove the protocol end to end offline.
    """

    def __init__(
        self,
        handler: EventHandler | None = None,
        config: RealtimeConfig | None = None,
    ) -> None:
        self._handler = handler or self._echo_handler
        self.config = config or RealtimeConfig()
        self._state = SessionState.NEW
        self._inbox: deque[RealtimeEvent] = deque()
        self._next_sequence = 0
        self.sent: list[RealtimeEvent] = []
        self.received: list[RealtimeEvent] = []

    @property
    def state(self) -> SessionState:
        return self._state

    def open(self) -> None:
        if self._state is SessionState.CLOSED:
            raise RuntimeError("a closed session cannot be reopened; create a new one")
        if self._state is SessionState.OPEN:
            return
        self._state = SessionState.OPEN
        modalities = list(self.config.modalities)
        self._enqueue(
            RealtimeEvent("session.created", {"modalities": modalities})
        )

    def send(self, event: RealtimeEvent) -> RealtimeEvent:
        """Accept a client event, run the handler, queue its replies.

        Returns the accepted event with its assigned sequence number.
        Handler exceptions become ``error`` events rather than crashing
        the session — a realtime channel must survive a bad turn.
        """
        if self._state is not SessionState.OPEN:
            raise RuntimeError(f"cannot send on a {self._state.value} session")
        accepted = event.with_sequence(self._next_sequence)
        self._next_sequence += 1
        self.sent.append(accepted)
        try:
            replies = self._handler(accepted)
        except Exception as exc:  # surfaced as an event, never swallowed
            replies = [error_event(str(exc), code="handler_error")]
        if replies is None:
            replies = []
        elif isinstance(replies, RealtimeEvent):
            replies = [replies]
        for reply in replies:
            self._enqueue(reply)
        return accepted

    def receive(self) -> RealtimeEvent | None:
        """Pop the next queued server event, or None if the queue is empty."""
        if not self._inbox:
            return None
        event = self._inbox.popleft()
        self.received.append(event)
        return event

    def drain(self) -> list[RealtimeEvent]:
        """Receive every currently queued event, in order."""
        events: list[RealtimeEvent] = []
        while True:
            event = self.receive()
            if event is None:
                return events
            events.append(event)

    def close(self) -> None:
        if self._state is SessionState.CLOSED:
            return
        self._state = SessionState.CLOSED
        self._inbox.clear()

    def __enter__(self) -> LoopbackSession:
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _enqueue(self, event: RealtimeEvent) -> None:
        sequenced = event.with_sequence(self._next_sequence)
        self._next_sequence += 1
        self._inbox.append(sequenced)

    @staticmethod
    def _echo_handler(event: RealtimeEvent) -> list[RealtimeEvent]:
        if event.type == "input.text":
            return [response_text(str(event.data.get("text", "")))]
        if event.type == "session.update":
            return [RealtimeEvent("session.updated", dict(event.data))]
        return []


class NetworkRealtimeSession:
    """Honest stub: no network transport is bundled in this ring.

    Exists so call sites can name the real thing and fail loudly with
    a clear reason instead of silently falling back to the loopback.
    """

    def __init__(self, endpoint: str, config: RealtimeConfig | None = None) -> None:
        if not endpoint.strip():
            raise ValueError("endpoint is required")
        self.endpoint = endpoint
        self.config = config or RealtimeConfig()
        self._state = SessionState.NEW

    @property
    def state(self) -> SessionState:
        return self._state

    def open(self) -> None:
        raise NotImplementedError(
            "no network realtime transport is bundled yet; "
            "use LoopbackSession offline or supply a transport behind RealtimeSession"
        )

    def send(self, event: RealtimeEvent) -> RealtimeEvent:
        raise NotImplementedError("network realtime transport not implemented")

    def receive(self) -> RealtimeEvent | None:
        raise NotImplementedError("network realtime transport not implemented")

    def close(self) -> None:
        self._state = SessionState.CLOSED
