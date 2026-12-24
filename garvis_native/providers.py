"""GARVIS native providers — Ring 2 of the native kernel migration.

ProCityHub / Adrien D. Thomas. Sole-ownership native code: standard
library only, zero vendor imports, no vendor names, no hardcoded
credentials. A provider is any body that speaks the Ring 1 types;
which body that is (local, hosted, deterministic) is Adrien's choice,
made through configuration, never baked into the kernel.

Two bodies ship here:
  - DeterministicLocalProvider: offline, reproducible, for tests and
    heartbeat proofs. Same input, same output, counter-based ids.
  - HttpProvider: generic HTTP body speaking the native wire format
    (ModelRequest JSON in, ModelResponse JSON out; NDJSON stream
    events when streaming). The API key is read at call time from the
    environment variable *named* in the config — the key itself is
    never stored in config, reprs, or error messages.

Compatibility: every provider also answers ``respond(request)`` in
the shape of the existing native_kernel.NativeModel protocol
(instructions / input_text / tools in, output_text / tool_calls /
usage_tokens out), so providers drop straight into HeartbeatRunner
without the runner knowing which body it governs. No retries live
here: retry/learning decisions belong to the heartbeat, not the body.
"""
from __future__ import annotations

import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol, runtime_checkable

from .types import (
    AuthenticationError,
    FinishReason,
    GarvisError,
    InvalidRequestError,
    Message,
    ModelRequest,
    ModelResponse,
    PermissionDeniedError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    ResponseCompleted,
    ResponseStarted,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallCompleted,
    ToolChoice,
    ToolDefinition,
    Usage,
    UsageEvent,
    stream_event_from_dict,
    stream_event_to_dict,
)

__all__ = [
    "Provider",
    "NativeCompatResponse",
    "NativeCompatMixin",
    "DeterministicLocalProvider",
    "HttpProviderConfig",
    "HttpRequest",
    "HttpResponse",
    "Transport",
    "UrllibTransport",
    "HttpProvider",
]


# --------------------------------------------------------------------------
# Provider protocol + compatibility with native_kernel.NativeModel
# --------------------------------------------------------------------------

@runtime_checkable
class Provider(Protocol):
    """The contract a model body must meet to serve the kernel."""

    name: str
    model: str

    def complete(self, request: ModelRequest) -> ModelResponse: ...

    def stream(self, request: ModelRequest) -> Iterator[StreamEvent]: ...


@dataclass(frozen=True)
class NativeCompatResponse:
    """Mirror of native_kernel.NativeResponse, kept dependency-free so
    this package never imports the slice module (or vice versa)."""

    output_text: str
    tool_calls: tuple[str, ...] = ()
    usage_tokens: int = 0


class NativeCompatMixin:
    """Gives a Provider the NativeModel ``respond`` shape by duck
    typing: the incoming request needs only ``instructions``,
    ``input_text`` and ``tools`` attributes."""

    name: str
    model: str

    def complete(self, request: ModelRequest) -> ModelResponse:
        raise NotImplementedError

    def respond(self, request: Any) -> NativeCompatResponse:
        messages: list[Message] = []
        instructions = getattr(request, "instructions", "") or ""
        if instructions.strip():
            messages.append(Message.system(instructions))
        messages.append(Message.user(getattr(request, "input_text", "") or ""))
        tools = tuple(
            ToolDefinition(name=str(tool_name))
            for tool_name in getattr(request, "tools", ()) or ()
        )
        response = self.complete(
            ModelRequest(model=self.model, messages=tuple(messages), tools=tools)
        )
        return NativeCompatResponse(
            output_text=response.output_text,
            tool_calls=tuple(call.name for call in response.tool_calls),
            usage_tokens=int(response.usage.total_tokens or 0),
        )


def _estimate_tokens(text: str) -> int:
    """Deterministic whitespace estimate for the local body only.
    Real bodies report their own usage; nothing here pretends to be
    a tokenizer."""
    return len(text.split())


# --------------------------------------------------------------------------
# Deterministic local provider
# --------------------------------------------------------------------------

class DeterministicLocalProvider(NativeCompatMixin):
    """Offline body with fully reproducible behaviour.

    Default behaviour echoes the last user message. Optionally script
    it: ``responses`` is a queue of strings (or ready ModelResponses)
    consumed in order, or ``handler`` maps a request to a string /
    ModelResponse. A forced tool_choice (a tool name, or REQUIRED)
    deterministically emits a call to that tool with empty arguments,
    which exercises the tool loop without any model at all.
    """

    name = "garvis-local-deterministic"

    def __init__(
        self,
        model: str = "garvis-echo-1",
        *,
        responses: tuple[str | ModelResponse, ...] = (),
        handler: Callable[[ModelRequest], str | ModelResponse] | None = None,
        chunk_size: int = 16,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise InvalidRequestError("local provider model required")
        if chunk_size < 1:
            raise InvalidRequestError("chunk_size must be >= 1")
        self.model = model
        self._queue = list(responses)
        self._handler = handler
        self._chunk_size = chunk_size
        self._counter = 0
        self.requests: list[ModelRequest] = []

    def _next_id(self) -> str:
        self._counter += 1
        return f"resp_local_{self._counter:06d}"

    def complete(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise InvalidRequestError("complete requires a ModelRequest")
        self.requests.append(request)
        response_id = self._next_id()

        forced = self._forced_tool(request)
        if forced is not None:
            call = ToolCall(
                name=forced, arguments={}, id=f"call_local_{self._counter:06d}"
            )
            return ModelResponse(
                id=response_id,
                model=self.model,
                message=Message.assistant(tool_calls=(call,)),
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(
                    input_tokens=_estimate_tokens(request.last_user_text),
                    output_tokens=0,
                ),
                created_at=0,
            )

        scripted: str | ModelResponse | None = None
        if self._handler is not None:
            scripted = self._handler(request)
        elif self._queue:
            scripted = self._queue.pop(0)
        if isinstance(scripted, ModelResponse):
            return replace(scripted, id=response_id, model=self.model)
        text = scripted if isinstance(scripted, str) else request.last_user_text
        return ModelResponse(
            id=response_id,
            model=self.model,
            message=Message.assistant(text.strip()),
            finish_reason=FinishReason.STOP,
            usage=Usage(
                input_tokens=_estimate_tokens(request.last_user_text),
                output_tokens=_estimate_tokens(text),
            ),
            created_at=0,
        )

    @staticmethod
    def _forced_tool(request: ModelRequest) -> str | None:
        choice = request.tool_choice
        if isinstance(choice, str) and not isinstance(choice, ToolChoice):
            return choice
        if choice is ToolChoice.REQUIRED and request.tools:
            return request.tools[0].name
        return None

    def stream(self, request: ModelRequest) -> Iterator[StreamEvent]:
        response = self.complete(replace(request, stream=True))
        yield ResponseStarted(response_id=response.id, model=response.model)
        text = response.output_text
        for start in range(0, len(text), self._chunk_size):
            yield TextDelta(
                delta=text[start:start + self._chunk_size],
                response_id=response.id,
            )
        for call in response.tool_calls:
            yield ToolCallCompleted(tool_call=call, response_id=response.id)
        yield UsageEvent(usage=response.usage, response_id=response.id)
        yield ResponseCompleted(response=response)


# --------------------------------------------------------------------------
# Generic HTTP provider
# --------------------------------------------------------------------------

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class HttpProviderConfig:
    """Where a hosted body lives and how to reach it.

    ``api_key_env`` is the *name* of an environment variable holding
    the key — never the key itself. ``path`` is appended to
    ``base_url``; the endpoint is expected to speak the native wire
    format (Ring 1 JSON). Extra headers may not set Authorization.
    """

    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_seconds: float = 30.0
    path: str = "/generate"
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise InvalidRequestError("base_url required")
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise InvalidRequestError(
                "base_url must be an http(s) URL with a host"
            )
        if parsed.username or parsed.password:
            raise InvalidRequestError(
                "base_url must not embed credentials; use api_key_env"
            )
        if parsed.query or parsed.fragment:
            raise InvalidRequestError("base_url must not carry query/fragment")
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        if not isinstance(self.model, str) or not self.model.strip():
            raise InvalidRequestError("model required")
        if self.api_key_env is not None and (
            not isinstance(self.api_key_env, str)
            or not _ENV_NAME_RE.match(self.api_key_env)
        ):
            raise InvalidRequestError(
                "api_key_env must be an environment variable name"
            )
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not 0 < float(self.timeout_seconds) <= 600
        ):
            raise InvalidRequestError(
                "timeout_seconds must be within (0, 600]"
            )
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))
        if not isinstance(self.path, str) or not self.path.startswith("/"):
            raise InvalidRequestError("path must start with '/'")
        headers = dict(self.extra_headers or {})
        for key, value in headers.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise InvalidRequestError("extra_headers must be str -> str")
            if key.lower() == "authorization":
                raise InvalidRequestError(
                    "extra_headers must not set Authorization; use api_key_env"
                )
        object.__setattr__(self, "extra_headers", headers)

    @property
    def url(self) -> str:
        return self.base_url + self.path


@dataclass(frozen=True)
class HttpRequest:
    method: str
    url: str
    headers: dict[str, str]
    body: bytes
    timeout_seconds: float


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""

    def header(self, name: str) -> str | None:
        for key, value in self.headers.items():
            if key.lower() == name.lower():
                return value
        return None


# A transport turns one HttpRequest into one HttpResponse. Tests
# inject a fake; production uses UrllibTransport. Transports raise
# TimeoutError / OSError for network failures and return (never
# raise) HTTP error statuses so the provider can map them uniformly.
Transport = Callable[[HttpRequest], HttpResponse]


class UrllibTransport:
    """Standard-library transport. No third-party HTTP stack."""

    def __call__(self, request: HttpRequest) -> HttpResponse:
        raw = urllib.request.Request(
            request.url,
            data=request.body,
            headers=request.headers,
            method=request.method,
        )
        try:
            with urllib.request.urlopen(
                raw, timeout=request.timeout_seconds
            ) as response:
                return HttpResponse(
                    status=response.status,
                    headers=dict(response.headers.items()),
                    body=response.read(),
                )
        except urllib.error.HTTPError as exc:
            return HttpResponse(
                status=exc.code,
                headers=dict(exc.headers.items()) if exc.headers else {},
                body=exc.read() if exc.fp is not None else b"",
            )
        except (TimeoutError, socket.timeout) as exc:
            raise TimeoutError(str(exc)) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise TimeoutError(str(exc.reason)) from exc
            raise OSError(str(exc.reason)) from exc


class HttpProvider(NativeCompatMixin):
    """A hosted body reached over HTTP in the native wire format.

    The config's model is authoritative: outgoing requests are
    rewritten to it, so a caller cannot silently bill a different
    model than the one configured. Error mapping:

      400/404/422 -> InvalidRequestError     401 -> AuthenticationError
      403         -> PermissionDeniedError   408/504 -> ProviderTimeoutError
      429         -> RateLimitError (+Retry-After when sent)
      5xx         -> ProviderUnavailableError
      other       -> ProviderResponseError
      malformed 2xx body -> ProviderResponseError
      transport timeout / network failure ->
          ProviderTimeoutError / ProviderUnavailableError
    """

    name = "garvis-http"

    def __init__(
        self,
        config: HttpProviderConfig,
        *,
        transport: Transport | None = None,
        environ: dict[str, str] | None = None,
    ) -> None:
        if not isinstance(config, HttpProviderConfig):
            raise InvalidRequestError("HttpProvider requires HttpProviderConfig")
        self.config = config
        self.model = config.model
        self._transport: Transport = transport or UrllibTransport()
        # Injectable for tests; defaults to the real environment.
        self._environ = os.environ if environ is None else environ

    # -- request plumbing --------------------------------------------------
    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self.config.extra_headers,
        }
        env_name = self.config.api_key_env
        if env_name is not None:
            key = self._environ.get(env_name, "")
            if not key:
                raise AuthenticationError(
                    f"environment variable {env_name} is not set; "
                    "cannot authenticate to provider"
                )
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _send(self, request: ModelRequest, *, stream: bool) -> HttpResponse:
        outgoing = replace(request, model=self.config.model, stream=stream)
        http_request = HttpRequest(
            method="POST",
            url=self.config.url,
            headers=self._headers(),
            body=json.dumps(outgoing.to_dict()).encode("utf-8"),
            timeout_seconds=self.config.timeout_seconds,
        )
        try:
            return self._transport(http_request)
        except (TimeoutError, socket.timeout) as exc:
            raise ProviderTimeoutError(
                f"provider timed out after "
                f"{self.config.timeout_seconds:g}s"
            ) from exc
        except OSError as exc:
            raise ProviderUnavailableError(
                f"provider unreachable: {exc}"
            ) from exc

    # -- error mapping ------------------------------------------------------
    @staticmethod
    def _error_message(response: HttpResponse) -> str:
        try:
            payload = json.loads(response.body.decode("utf-8", "replace"))
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict) and isinstance(
                error.get("message"), str
            ):
                return str(error["message"])[:500]
            if isinstance(payload.get("message"), str):
                return str(payload["message"])[:500]
        return f"provider returned HTTP {response.status}"

    def _raise_for_status(self, response: HttpResponse) -> None:
        status = response.status
        if 200 <= status < 300:
            return
        message = self._error_message(response)
        details: dict[str, Any] = {}
        if status == 429:
            retry_after = response.header("Retry-After")
            if retry_after is not None:
                try:
                    details["retry_after_seconds"] = float(retry_after)
                except ValueError:
                    pass
            raise RateLimitError(
                message, status_code=status, details=details
            )
        mapping: dict[int, type[GarvisError]] = {
            400: InvalidRequestError,
            401: AuthenticationError,
            403: PermissionDeniedError,
            404: InvalidRequestError,
            408: ProviderTimeoutError,
            422: InvalidRequestError,
            504: ProviderTimeoutError,
        }
        error_type = mapping.get(status)
        if error_type is None:
            error_type = (
                ProviderUnavailableError
                if status >= 500
                else ProviderResponseError
            )
        raise error_type(message, status_code=status, details=details)

    # -- Provider interface -------------------------------------------------
    def complete(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise InvalidRequestError("complete requires a ModelRequest")
        response = self._send(request, stream=False)
        self._raise_for_status(response)
        try:
            payload = json.loads(response.body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProviderResponseError(
                "provider returned a non-JSON body"
            ) from exc
        try:
            return ModelResponse.from_dict(payload)
        except GarvisError as exc:
            raise ProviderResponseError(
                f"provider response failed native validation: {exc.message}"
            ) from exc

    def stream(self, request: ModelRequest) -> Iterator[StreamEvent]:
        """NDJSON stream: one Ring 1 stream-event object per line."""
        if not isinstance(request, ModelRequest):
            raise InvalidRequestError("stream requires a ModelRequest")
        response = self._send(request, stream=True)
        self._raise_for_status(response)
        try:
            text = response.body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProviderResponseError(
                "provider stream was not UTF-8"
            ) from exc
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                yield stream_event_from_dict(payload)
            except (ValueError, GarvisError) as exc:
                if isinstance(exc, ProviderResponseError):
                    raise
                raise ProviderResponseError(
                    f"provider stream line failed native validation: {exc}"
                ) from exc


def events_to_ndjson(events: Iterator[StreamEvent]) -> bytes:
    """Serialize stream events as NDJSON — the server-side mirror of
    HttpProvider.stream, useful for local bodies and tests."""
    return "".join(
        json.dumps(stream_event_to_dict(event)) + "\n" for event in events
    ).encode("utf-8")
