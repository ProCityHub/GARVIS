"""GARVIS native types — Ring 1 of the native kernel migration.

ProCityHub / Adrien D. Thomas. Sole-ownership native code: plain
dataclasses, standard library only, zero vendor imports. These types
replace the upstream-derived response/item types so the kernel
interface no longer depends on any vendor SDK's type system.

Canonical math (Adrien D. Thomas), for reference where scores appear:
  phi = (1+sqrt(5))/2, alpha = 1/phi, beta = 1/phi^2, alpha+beta = 1
  Lattice Law  C = O * A^alpha * B^beta   (positive finite inputs)
The retracted scalar form is never used anywhere in this package.

Wire format: every public dataclass round-trips through
to_dict()/from_dict() using only JSON-safe values. from_dict is
strict — unknown keys and wrong types raise InvalidRequestError —
so a malformed body fails loudly instead of propagating silently.
"""
from __future__ import annotations

import copy
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeVar, Union, cast

__all__ = [
    "make_id",
    "Role",
    "FinishReason",
    "ToolChoice",
    "TextPart",
    "ImagePart",
    "ContentPart",
    "ToolDefinition",
    "ToolCall",
    "ToolResult",
    "Message",
    "Usage",
    "ModelRequest",
    "ModelResponse",
    "ResponseStarted",
    "TextDelta",
    "ToolCallDelta",
    "ToolCallCompleted",
    "UsageEvent",
    "ResponseCompleted",
    "StreamErrorEvent",
    "StreamEvent",
    "stream_event_to_dict",
    "stream_event_from_dict",
    "GarvisError",
    "InvalidRequestError",
    "AuthenticationError",
    "PermissionDeniedError",
    "RateLimitError",
    "ContextLengthError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "ProviderResponseError",
    "ToolExecutionError",
]

_ID_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def make_id(prefix: str = "garvis") -> str:
    """Return a fresh opaque id like ``resp_9f2c...`` (uuid4 hex)."""
    if not isinstance(prefix, str) or not _ID_PREFIX_RE.match(prefix):
        raise InvalidRequestError(f"invalid id prefix: {prefix!r}")
    return f"{prefix}_{uuid.uuid4().hex}"


# --------------------------------------------------------------------------
# Errors (typed exceptions)
# --------------------------------------------------------------------------

class GarvisError(Exception):
    """Base for every error the native kernel raises on purpose.

    Carries a stable machine-readable ``code``, whether a retry could
    plausibly succeed, and the HTTP status when one was involved.
    Messages must never contain credentials.
    """

    code = "garvis_error"
    retryable = False
    status_code: int | None = None

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        retryable: bool | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable
        if status_code is not None:
            self.status_code = status_code
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "status_code": self.status_code,
            "details": copy.deepcopy(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GarvisError:
        if not isinstance(data, dict):
            raise InvalidRequestError("error payload must be an object")
        _check_keys(
            data,
            {"type", "code", "message", "retryable", "status_code", "details"},
            "error",
        )
        target = _ERROR_TYPES.get(str(data.get("type", "")), GarvisError)
        message = data.get("message")
        if not isinstance(message, str) or not message:
            raise InvalidRequestError("error payload requires a message")
        return target(
            message,
            code=data.get("code"),
            retryable=data.get("retryable"),
            status_code=data.get("status_code"),
            details=data.get("details") or {},
        )


class InvalidRequestError(GarvisError, ValueError):
    """Caller supplied something invalid. Also a ValueError so plain
    validation call-sites keep working."""

    code = "invalid_request"
    status_code = 400


class AuthenticationError(GarvisError):
    code = "authentication_failed"
    status_code = 401


class PermissionDeniedError(GarvisError):
    code = "permission_denied"
    status_code = 403


class RateLimitError(GarvisError):
    code = "rate_limited"
    retryable = True
    status_code = 429

    @property
    def retry_after_seconds(self) -> float | None:
        value = self.details.get("retry_after_seconds")
        return float(value) if isinstance(value, (int, float)) else None


class ContextLengthError(InvalidRequestError):
    code = "context_length_exceeded"


class ProviderTimeoutError(GarvisError):
    code = "provider_timeout"
    retryable = True
    status_code = 504


class ProviderUnavailableError(GarvisError):
    code = "provider_unavailable"
    retryable = True
    status_code = 503


class ProviderResponseError(GarvisError):
    """The body answered, but not in the native wire format."""

    code = "provider_response_invalid"


class ToolExecutionError(GarvisError):
    code = "tool_execution_failed"


_ERROR_TYPES: dict[str, type[GarvisError]] = {
    cls.__name__: cls
    for cls in (
        GarvisError,
        InvalidRequestError,
        AuthenticationError,
        PermissionDeniedError,
        RateLimitError,
        ContextLengthError,
        ProviderTimeoutError,
        ProviderUnavailableError,
        ProviderResponseError,
        ToolExecutionError,
    )
}


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _check_keys(data: dict[str, Any], allowed: set[str], what: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise InvalidRequestError(
            f"unknown field(s) in {what}: {sorted(unknown)}"
        )


def _require_str(value: Any, what: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise InvalidRequestError(f"{what} must be a non-empty string")
    return value


def _require_int(value: Any, what: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise InvalidRequestError(f"{what} must be an integer >= {minimum}")
    return int(value)


def _json_dict(value: Any, what: str) -> dict[str, Any]:
    """Validate a JSON-object field; return a deep copy."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise InvalidRequestError(f"{what} must be an object")
    if not all(isinstance(k, str) for k in value):
        raise InvalidRequestError(f"{what} keys must be strings")
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise InvalidRequestError(f"{what} must be JSON-serializable") from exc
    return copy.deepcopy(value)


_T = TypeVar("_T")


def _tuple_of(
    value: Any,
    item_type: type[_T] | tuple[type[_T], ...],
    what: str,
) -> tuple[_T, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise InvalidRequestError(f"{what} must be a sequence")
    items = tuple(value)
    for item in items:
        if not isinstance(item, item_type):
            if isinstance(item_type, tuple):
                expected = " or ".join(t.__name__ for t in item_type)
            else:
                expected = item_type.__name__
            raise InvalidRequestError(
                f"{what} items must be {expected}, "
                f"got {type(item).__name__}"
            )
    return cast(tuple[_T, ...], items)


# --------------------------------------------------------------------------
# Roles, finish reasons, tool choice
# --------------------------------------------------------------------------

class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

    @classmethod
    def from_value(cls, value: Any) -> Role:
        try:
            return cls(value)
        except ValueError:
            raise InvalidRequestError(f"unknown role: {value!r}") from None


class FinishReason(str, Enum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    CANCELLED = "cancelled"
    ERROR = "error"

    @classmethod
    def from_value(cls, value: Any) -> FinishReason:
        try:
            return cls(value)
        except ValueError:
            raise InvalidRequestError(
                f"unknown finish_reason: {value!r}"
            ) from None


class ToolChoice(str, Enum):
    """AUTO/NONE/REQUIRED, or a bare tool name (plain str) to force
    one specific tool. ModelRequest validates the name exists."""

    AUTO = "auto"
    NONE = "none"
    REQUIRED = "required"


# --------------------------------------------------------------------------
# Content parts
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TextPart:
    text: str
    type: str = field(default="text", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise InvalidRequestError("text part requires a string")

    def to_dict(self) -> dict[str, Any]:
        return {"type": "text", "text": self.text}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextPart:
        _check_keys(data, {"type", "text"}, "text part")
        return cls(text=_require_str(data.get("text"), "text", allow_empty=True))


@dataclass(frozen=True)
class ImagePart:
    """An image by URL or by inline base64 data — exactly one."""

    url: str | None = None
    data_base64: str | None = None
    media_type: str = "image/png"
    type: str = field(default="image", init=False)

    def __post_init__(self) -> None:
        if bool(self.url) == bool(self.data_base64):
            raise InvalidRequestError(
                "image part requires exactly one of url / data_base64"
            )
        if self.url is not None and not self.url.startswith(
            ("http://", "https://", "data:")
        ):
            raise InvalidRequestError("image url must be http(s) or data:")
        _require_str(self.media_type, "image media_type")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "image",
            "url": self.url,
            "data_base64": self.data_base64,
            "media_type": self.media_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImagePart:
        _check_keys(
            data, {"type", "url", "data_base64", "media_type"}, "image part"
        )
        return cls(
            url=data.get("url"),
            data_base64=data.get("data_base64"),
            media_type=data.get("media_type") or "image/png",
        )


ContentPart = Union[TextPart, ImagePart]
_PART_TYPES: dict[str, Any] = {"text": TextPart, "image": ImagePart}


def _part_from_dict(data: Any) -> ContentPart:
    if not isinstance(data, dict):
        raise InvalidRequestError("content part must be an object")
    cls = _PART_TYPES.get(str(data.get("type", "")))
    if cls is None:
        raise InvalidRequestError(
            f"unknown content part type: {data.get('type')!r}"
        )
    return cast(ContentPart, cls.from_dict(data))


# --------------------------------------------------------------------------
# Tools: definition / call / result
# --------------------------------------------------------------------------

def _validate_tool_name(name: Any) -> str:
    if not isinstance(name, str) or not _TOOL_NAME_RE.match(name):
        raise InvalidRequestError(
            "tool name must match [A-Za-z0-9_-]{1,64}: " f"{name!r}"
        )
    return name


@dataclass(frozen=True)
class ToolDefinition:
    """A tool the model may call. ``parameters`` is a JSON-Schema-style
    object describing the arguments; it is carried, not interpreted."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    strict: bool = False

    def __post_init__(self) -> None:
        _validate_tool_name(self.name)
        if not isinstance(self.description, str):
            raise InvalidRequestError("tool description must be a string")
        object.__setattr__(
            self, "parameters", _json_dict(self.parameters, "tool parameters")
        )
        if not isinstance(self.strict, bool):
            raise InvalidRequestError("tool strict must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
            "strict": self.strict,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolDefinition:
        if not isinstance(data, dict):
            raise InvalidRequestError("tool definition must be an object")
        _check_keys(
            data, {"name", "description", "parameters", "strict"},
            "tool definition",
        )
        return cls(
            name=_require_str(data.get("name"), "tool name"),
            description=data.get("description") or "",
            parameters=data.get("parameters") or {},
            strict=bool(data.get("strict", False)),
        )


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: make_id("call"))

    def __post_init__(self) -> None:
        _validate_tool_name(self.name)
        _require_str(self.id, "tool call id")
        object.__setattr__(
            self, "arguments", _json_dict(self.arguments, "tool arguments")
        )

    @property
    def arguments_json(self) -> str:
        return json.dumps(self.arguments, sort_keys=True)

    @classmethod
    def from_arguments_json(
        cls, name: str, arguments_json: str, id: str | None = None
    ) -> ToolCall:
        try:
            parsed = json.loads(arguments_json) if arguments_json else {}
        except (TypeError, ValueError) as exc:
            raise InvalidRequestError(
                "tool arguments are not valid JSON"
            ) from exc
        if not isinstance(parsed, dict):
            raise InvalidRequestError("tool arguments JSON must be an object")
        return cls(name=name, arguments=parsed, **({"id": id} if id else {}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": copy.deepcopy(self.arguments),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        if not isinstance(data, dict):
            raise InvalidRequestError("tool call must be an object")
        _check_keys(data, {"id", "name", "arguments"}, "tool call")
        return cls(
            name=_require_str(data.get("name"), "tool call name"),
            arguments=data.get("arguments") or {},
            id=data.get("id") or make_id("call"),
        )


@dataclass(frozen=True)
class ToolResult:
    """The outcome of executing a ToolCall, fed back to the model."""

    tool_call_id: str
    content: tuple[ContentPart, ...] = ()
    name: str | None = None
    is_error: bool = False

    def __post_init__(self) -> None:
        _require_str(self.tool_call_id, "tool result tool_call_id")
        if self.name is not None:
            _validate_tool_name(self.name)
        parts = _tuple_of(
            self.content, (TextPart, ImagePart), "tool result content"
        )
        object.__setattr__(self, "content", parts)
        if not isinstance(self.is_error, bool):
            raise InvalidRequestError("tool result is_error must be a bool")

    @classmethod
    def text(
        cls,
        tool_call_id: str,
        text: str,
        *,
        name: str | None = None,
        is_error: bool = False,
    ) -> ToolResult:
        return cls(
            tool_call_id=tool_call_id,
            content=(TextPart(text),),
            name=name,
            is_error=is_error,
        )

    @property
    def text_content(self) -> str:
        return "".join(p.text for p in self.content if isinstance(p, TextPart))

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": [p.to_dict() for p in self.content],
            "is_error": self.is_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolResult:
        if not isinstance(data, dict):
            raise InvalidRequestError("tool result must be an object")
        _check_keys(
            data, {"tool_call_id", "name", "content", "is_error"},
            "tool result",
        )
        return cls(
            tool_call_id=_require_str(
                data.get("tool_call_id"), "tool result tool_call_id"
            ),
            name=data.get("name"),
            content=tuple(
                _part_from_dict(p) for p in data.get("content") or []
            ),
            is_error=bool(data.get("is_error", False)),
        )


# --------------------------------------------------------------------------
# Message
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Message:
    """One turn. Invariants:
    - tool_calls only on assistant messages;
    - tool_call_id required on, and only on, tool messages;
    - a message must carry content, tool calls, or both.
    """

    role: Role
    content: tuple[ContentPart, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    id: str = field(default_factory=lambda: make_id("msg"))

    def __post_init__(self) -> None:
        role = self.role if isinstance(self.role, Role) else Role.from_value(self.role)
        object.__setattr__(self, "role", role)
        object.__setattr__(
            self,
            "content",
            _tuple_of(
                self.content, (TextPart, ImagePart), "message content"
            ),
        )
        object.__setattr__(
            self,
            "tool_calls",
            _tuple_of(self.tool_calls, ToolCall, "message tool_calls"),
        )
        _require_str(self.id, "message id")
        if self.tool_calls and role is not Role.ASSISTANT:
            raise InvalidRequestError("only assistant messages carry tool_calls")
        if role is Role.TOOL:
            _require_str(self.tool_call_id, "tool message tool_call_id")
        elif self.tool_call_id is not None:
            raise InvalidRequestError(
                "tool_call_id is only allowed on tool messages"
            )
        if not self.content and not self.tool_calls:
            raise InvalidRequestError(
                "message requires content and/or tool_calls"
            )
        call_ids = [c.id for c in self.tool_calls]
        if len(set(call_ids)) != len(call_ids):
            raise InvalidRequestError("duplicate tool call ids in message")

    # -- constructors ------------------------------------------------------
    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role=Role.SYSTEM, content=(TextPart(text),))

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role=Role.USER, content=(TextPart(text),))

    @classmethod
    def assistant(
        cls,
        text: str = "",
        *,
        tool_calls: tuple[ToolCall, ...] = (),
    ) -> Message:
        content = (TextPart(text),) if text else ()
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tool_calls)

    @classmethod
    def tool(cls, result: ToolResult) -> Message:
        content = result.content or (TextPart(""),)
        return cls(
            role=Role.TOOL,
            content=content,
            tool_call_id=result.tool_call_id,
            name=result.name,
        )

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.content if isinstance(p, TextPart))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role.value,
            "content": [p.to_dict() for p in self.content],
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "tool_call_id": self.tool_call_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        if not isinstance(data, dict):
            raise InvalidRequestError("message must be an object")
        _check_keys(
            data,
            {"id", "role", "content", "tool_calls", "tool_call_id", "name"},
            "message",
        )
        return cls(
            role=Role.from_value(data.get("role")),
            content=tuple(
                _part_from_dict(p) for p in data.get("content") or []
            ),
            tool_calls=tuple(
                ToolCall.from_dict(c) for c in data.get("tool_calls") or []
            ),
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
            id=data.get("id") or make_id("msg"),
        )


# --------------------------------------------------------------------------
# Usage
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "input_tokens",
            "output_tokens",
            "cached_input_tokens",
            "reasoning_tokens",
        ):
            _require_int(getattr(self, name), f"usage {name}")
        if self.cached_input_tokens > self.input_tokens:
            raise InvalidRequestError(
                "cached_input_tokens cannot exceed input_tokens"
            )
        expected = self.input_tokens + self.output_tokens
        if self.total_tokens is None:
            object.__setattr__(self, "total_tokens", expected)
        elif _require_int(self.total_tokens, "usage total_tokens") != expected:
            raise InvalidRequestError(
                "total_tokens must equal input_tokens + output_tokens"
            )

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=(
                self.cached_input_tokens + other.cached_input_tokens
            ),
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Usage:
        if not isinstance(data, dict):
            raise InvalidRequestError("usage must be an object")
        _check_keys(
            data,
            {
                "input_tokens",
                "output_tokens",
                "cached_input_tokens",
                "reasoning_tokens",
                "total_tokens",
            },
            "usage",
        )
        return cls(
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            cached_input_tokens=data.get("cached_input_tokens", 0),
            reasoning_tokens=data.get("reasoning_tokens", 0),
            total_tokens=data.get("total_tokens"),
        )


# --------------------------------------------------------------------------
# Request / response
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelRequest:
    """One model invocation. ``tool_choice`` is a ToolChoice or the
    name of one defined tool to force."""

    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolDefinition, ...] = ()
    tool_choice: ToolChoice | str = ToolChoice.AUTO
    temperature: float | None = None
    max_output_tokens: int | None = None
    stream: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: make_id("req"))

    def __post_init__(self) -> None:
        _require_str(self.model, "request model")
        _require_str(self.id, "request id")
        messages = _tuple_of(self.messages, Message, "request messages")
        if not messages:
            raise InvalidRequestError("request requires at least one message")
        object.__setattr__(self, "messages", messages)
        tools = _tuple_of(self.tools, ToolDefinition, "request tools")
        object.__setattr__(self, "tools", tools)
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise InvalidRequestError("duplicate tool names in request")

        choice = self.tool_choice
        if isinstance(choice, str) and not isinstance(choice, ToolChoice):
            if choice in (c.value for c in ToolChoice):
                choice = ToolChoice(choice)
            else:
                _validate_tool_name(choice)
                if choice not in names:
                    raise InvalidRequestError(
                        f"tool_choice names undefined tool: {choice!r}"
                    )
        elif not isinstance(choice, ToolChoice):
            raise InvalidRequestError("tool_choice must be ToolChoice or tool name")
        object.__setattr__(self, "tool_choice", choice)
        if choice is ToolChoice.REQUIRED and not tools:
            raise InvalidRequestError(
                "tool_choice=required needs at least one tool"
            )
        if self.temperature is not None:
            if isinstance(self.temperature, bool) or not isinstance(
                self.temperature, (int, float)
            ):
                raise InvalidRequestError("temperature must be a number")
            if not 0.0 <= float(self.temperature) <= 2.0:
                raise InvalidRequestError("temperature must be within [0, 2]")
            object.__setattr__(self, "temperature", float(self.temperature))
        if self.max_output_tokens is not None:
            _require_int(
                self.max_output_tokens, "max_output_tokens", minimum=1
            )
        if not isinstance(self.stream, bool):
            raise InvalidRequestError("stream must be a bool")
        object.__setattr__(
            self, "metadata", _json_dict(self.metadata, "request metadata")
        )

    @property
    def last_user_text(self) -> str:
        for message in reversed(self.messages):
            if message.role is Role.USER:
                return message.text
        return ""

    def to_dict(self) -> dict[str, Any]:
        choice = self.tool_choice
        return {
            "id": self.id,
            "model": self.model,
            "messages": [m.to_dict() for m in self.messages],
            "tools": [t.to_dict() for t in self.tools],
            "tool_choice": choice.value if isinstance(choice, ToolChoice) else choice,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "stream": self.stream,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelRequest:
        if not isinstance(data, dict):
            raise InvalidRequestError("request must be an object")
        _check_keys(
            data,
            {
                "id", "model", "messages", "tools", "tool_choice",
                "temperature", "max_output_tokens", "stream", "metadata",
            },
            "request",
        )
        return cls(
            model=_require_str(data.get("model"), "request model"),
            messages=tuple(
                Message.from_dict(m) for m in data.get("messages") or []
            ),
            tools=tuple(
                ToolDefinition.from_dict(t) for t in data.get("tools") or []
            ),
            tool_choice=data.get("tool_choice") or ToolChoice.AUTO,
            temperature=data.get("temperature"),
            max_output_tokens=data.get("max_output_tokens"),
            stream=bool(data.get("stream", False)),
            metadata=data.get("metadata") or {},
            id=data.get("id") or make_id("req"),
        )


@dataclass(frozen=True)
class ModelResponse:
    """One completed model invocation: an assistant message plus the
    accounting around it."""

    model: str
    message: Message
    finish_reason: FinishReason = FinishReason.STOP
    usage: Usage = field(default_factory=Usage)
    id: str = field(default_factory=lambda: make_id("resp"))
    created_at: int = field(default_factory=lambda: int(time.time()))
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_str(self.model, "response model")
        _require_str(self.id, "response id")
        if not isinstance(self.message, Message):
            raise InvalidRequestError("response message must be a Message")
        if self.message.role is not Role.ASSISTANT:
            raise InvalidRequestError("response message must be assistant role")
        reason = self.finish_reason
        if not isinstance(reason, FinishReason):
            reason = FinishReason.from_value(reason)
            object.__setattr__(self, "finish_reason", reason)
        if self.message.tool_calls and reason is FinishReason.STOP:
            object.__setattr__(
                self, "finish_reason", FinishReason.TOOL_CALLS
            )
        if not isinstance(self.usage, Usage):
            raise InvalidRequestError("response usage must be a Usage")
        _require_int(self.created_at, "response created_at")
        object.__setattr__(
            self, "metadata", _json_dict(self.metadata, "response metadata")
        )

    @property
    def output_text(self) -> str:
        return self.message.text

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return self.message.tool_calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "message": self.message.to_dict(),
            "finish_reason": self.finish_reason.value,
            "usage": self.usage.to_dict(),
            "created_at": self.created_at,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelResponse:
        if not isinstance(data, dict):
            raise InvalidRequestError("response must be an object")
        _check_keys(
            data,
            {
                "id", "model", "message", "finish_reason", "usage",
                "created_at", "metadata",
            },
            "response",
        )
        if not isinstance(data.get("message"), dict):
            raise InvalidRequestError("response requires a message object")
        return cls(
            model=_require_str(data.get("model"), "response model"),
            message=Message.from_dict(data["message"]),
            finish_reason=FinishReason.from_value(
                data.get("finish_reason") or FinishReason.STOP.value
            ),
            usage=Usage.from_dict(data.get("usage") or {}),
            id=data.get("id") or make_id("resp"),
            created_at=data.get("created_at") or int(time.time()),
            metadata=data.get("metadata") or {},
        )


# --------------------------------------------------------------------------
# Stream events
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ResponseStarted:
    response_id: str
    model: str
    type: str = field(default="response_started", init=False)

    def __post_init__(self) -> None:
        _require_str(self.response_id, "response_id")
        _require_str(self.model, "model")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "response_id": self.response_id,
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResponseStarted:
        _check_keys(data, {"type", "response_id", "model"}, "stream event")
        return cls(
            response_id=_require_str(data.get("response_id"), "response_id"),
            model=_require_str(data.get("model"), "model"),
        )


@dataclass(frozen=True)
class TextDelta:
    delta: str
    response_id: str = ""
    type: str = field(default="text_delta", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.delta, str):
            raise InvalidRequestError("text delta must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "response_id": self.response_id,
            "delta": self.delta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextDelta:
        _check_keys(data, {"type", "response_id", "delta"}, "stream event")
        return cls(
            delta=_require_str(data.get("delta"), "delta", allow_empty=True),
            response_id=data.get("response_id") or "",
        )


@dataclass(frozen=True)
class ToolCallDelta:
    """Incremental tool-call arguments, as raw JSON text fragments."""

    tool_call_id: str
    arguments_delta: str = ""
    name: str | None = None
    response_id: str = ""
    type: str = field(default="tool_call_delta", init=False)

    def __post_init__(self) -> None:
        _require_str(self.tool_call_id, "tool_call_id")
        if not isinstance(self.arguments_delta, str):
            raise InvalidRequestError("arguments_delta must be a string")
        if self.name is not None:
            _validate_tool_name(self.name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "response_id": self.response_id,
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "arguments_delta": self.arguments_delta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCallDelta:
        _check_keys(
            data,
            {"type", "response_id", "tool_call_id", "name", "arguments_delta"},
            "stream event",
        )
        return cls(
            tool_call_id=_require_str(
                data.get("tool_call_id"), "tool_call_id"
            ),
            arguments_delta=data.get("arguments_delta") or "",
            name=data.get("name"),
            response_id=data.get("response_id") or "",
        )


@dataclass(frozen=True)
class ToolCallCompleted:
    tool_call: ToolCall
    response_id: str = ""
    type: str = field(default="tool_call_completed", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.tool_call, ToolCall):
            raise InvalidRequestError("tool_call must be a ToolCall")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "response_id": self.response_id,
            "tool_call": self.tool_call.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCallCompleted:
        _check_keys(
            data, {"type", "response_id", "tool_call"}, "stream event"
        )
        return cls(
            tool_call=ToolCall.from_dict(data.get("tool_call") or {}),
            response_id=data.get("response_id") or "",
        )


@dataclass(frozen=True)
class UsageEvent:
    usage: Usage
    response_id: str = ""
    type: str = field(default="usage", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.usage, Usage):
            raise InvalidRequestError("usage must be a Usage")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "response_id": self.response_id,
            "usage": self.usage.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UsageEvent:
        _check_keys(data, {"type", "response_id", "usage"}, "stream event")
        return cls(
            usage=Usage.from_dict(data.get("usage") or {}),
            response_id=data.get("response_id") or "",
        )


@dataclass(frozen=True)
class ResponseCompleted:
    response: ModelResponse
    type: str = field(default="response_completed", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.response, ModelResponse):
            raise InvalidRequestError("response must be a ModelResponse")

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "response": self.response.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResponseCompleted:
        _check_keys(data, {"type", "response"}, "stream event")
        return cls(response=ModelResponse.from_dict(data.get("response") or {}))


@dataclass(frozen=True)
class StreamErrorEvent:
    error: GarvisError
    response_id: str = ""
    type: str = field(default="error", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.error, GarvisError):
            raise InvalidRequestError("error must be a GarvisError")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "response_id": self.response_id,
            "error": self.error.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreamErrorEvent:
        _check_keys(data, {"type", "response_id", "error"}, "stream event")
        return cls(
            error=GarvisError.from_dict(data.get("error") or {}),
            response_id=data.get("response_id") or "",
        )


StreamEvent = Union[
    ResponseStarted,
    TextDelta,
    ToolCallDelta,
    ToolCallCompleted,
    UsageEvent,
    ResponseCompleted,
    StreamErrorEvent,
]

_EVENT_TYPES: dict[str, Any] = {
    "response_started": ResponseStarted,
    "text_delta": TextDelta,
    "tool_call_delta": ToolCallDelta,
    "tool_call_completed": ToolCallCompleted,
    "usage": UsageEvent,
    "response_completed": ResponseCompleted,
    "error": StreamErrorEvent,
}


def stream_event_to_dict(event: StreamEvent) -> dict[str, Any]:
    if not isinstance(event, tuple(_EVENT_TYPES.values())):
        raise InvalidRequestError(
            f"not a stream event: {type(event).__name__}"
        )
    return event.to_dict()


def stream_event_from_dict(data: dict[str, Any]) -> StreamEvent:
    if not isinstance(data, dict):
        raise InvalidRequestError("stream event must be an object")
    cls = _EVENT_TYPES.get(str(data.get("type", "")))
    if cls is None:
        raise InvalidRequestError(
            f"unknown stream event type: {data.get('type')!r}"
        )
    return cast(StreamEvent, cls.from_dict(data))
