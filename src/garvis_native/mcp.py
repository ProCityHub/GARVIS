"""GARVIS native tool protocol — ProCityHub / Adrien D. Thomas.

Ring 5: MCP-style tool server/client interfaces over an in-memory
transport. Messages are JSON-RPC-shaped dataclasses (``tools/list``,
``tools/call``, ``ping``, ``initialize``) so a real wire transport can
carry them later without changing the shapes.

Honesty note: this is an MCP-*style* interface built for GARVIS. It
does not claim conformance to any external specification, and no
network transport is bundled — ``NetworkToolTransport`` says so loudly.
This module is new GARVIS-native code, standard library only.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

PROTOCOL_VERSION = "garvis-tool-protocol-1"
SERVER_NAME = "garvis-native-tools"

# JSON-RPC 2.0 reserved error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_TOOL_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")

ToolHandler = Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class ToolDefinition:
    """A tool the server offers: name, description, argument schema.

    ``input_schema`` is a JSON-Schema-shaped mapping; this ring stores
    and advertises it but does not validate arguments against it —
    handlers validate their own inputs and raise ``ValueError`` for
    bad ones, which the server reports as a tool error.
    """

    name: str
    description: str = ""
    input_schema: Mapping[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def __post_init__(self) -> None:
        if not _TOOL_NAME.match(self.name or ""):
            raise ValueError(
                f"invalid tool name {self.name!r}; must start with a letter and "
                "contain only letters, digits, '_', '.', '-'"
            )
        if not isinstance(self.input_schema, Mapping):
            raise ValueError("input_schema must be a mapping")
        object.__setattr__(self, "input_schema", dict(self.input_schema))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": dict(self.input_schema),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ToolDefinition:
        return cls(
            name=str(payload["name"]),
            description=str(payload.get("description", "")),
            input_schema=payload.get("inputSchema") or {"type": "object", "properties": {}},
        )


@dataclass(frozen=True)
class JsonRpcError:
    code: int
    message: str
    data: Any = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            payload["data"] = self.data
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> JsonRpcError:
        return cls(
            code=int(payload["code"]),
            message=str(payload["message"]),
            data=payload.get("data"),
        )


@dataclass(frozen=True)
class JsonRpcRequest:
    """One request (or notification, when ``id`` is None)."""

    method: str
    params: Mapping[str, Any] = field(default_factory=dict)
    id: int | str | None = None
    jsonrpc: str = "2.0"

    def __post_init__(self) -> None:
        if self.jsonrpc != "2.0":
            raise ValueError(f"unsupported jsonrpc version {self.jsonrpc!r}")
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("method must be a non-empty string")
        if not isinstance(self.params, Mapping):
            raise ValueError("params must be a mapping")
        object.__setattr__(self, "params", dict(self.params))

    @property
    def is_notification(self) -> bool:
        return self.id is None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "method": self.method,
            "params": dict(self.params),
        }
        if self.id is not None:
            payload["id"] = self.id
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> JsonRpcRequest:
        if not isinstance(payload, Mapping):
            raise ValueError("request must be a mapping")
        return cls(
            method=payload.get("method", ""),
            params=payload.get("params") or {},
            id=payload.get("id"),
            jsonrpc=str(payload.get("jsonrpc", "2.0")),
        )


@dataclass(frozen=True)
class JsonRpcResponse:
    """Exactly one of ``result`` / ``error`` is set."""

    id: int | str | None
    result: Any = None
    error: JsonRpcError | None = None
    jsonrpc: str = "2.0"

    def __post_init__(self) -> None:
        if (self.result is None) == (self.error is None):
            raise ValueError("response must carry exactly one of result or error")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error is not None:
            payload["error"] = self.error.to_dict()
        else:
            payload["result"] = self.result
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> JsonRpcResponse:
        error = payload.get("error")
        return cls(
            id=payload.get("id"),
            result=payload.get("result"),
            error=JsonRpcError.from_dict(error) if error else None,
            jsonrpc=str(payload.get("jsonrpc", "2.0")),
        )


class ToolCallError(RuntimeError):
    """Raised client-side when the server returns a JSON-RPC error."""

    def __init__(self, error: JsonRpcError) -> None:
        super().__init__(f"tool protocol error {error.code}: {error.message}")
        self.error = error


@runtime_checkable
class ToolTransport(Protocol):
    """Carries one request mapping and returns one response mapping
    (or None for a notification). In-memory today; wire later."""

    def send(self, payload: Mapping[str, Any]) -> Mapping[str, Any] | None: ...


class InMemoryToolServer:
    """Tool registry + dispatcher. Pure in-memory, fully testable.

    Tool execution failures are reported MCP-style as a result with
    ``isError: true`` (the call reached the tool; the tool failed),
    while protocol failures — unknown method, malformed params,
    unknown tool — are JSON-RPC errors.
    """

    def __init__(self, name: str = SERVER_NAME) -> None:
        self.name = name
        self._tools: dict[str, tuple[ToolDefinition, ToolHandler]] = {}

    def register(
        self, definition: ToolDefinition, handler: ToolHandler
    ) -> ToolDefinition:
        if definition.name in self._tools:
            raise ValueError(f"tool {definition.name!r} is already registered")
        self._tools[definition.name] = (definition, handler)
        return definition

    def tool(
        self, name: str, description: str = "", input_schema: Mapping[str, Any] | None = None
    ) -> Callable[[ToolHandler], ToolHandler]:
        """Decorator form of ``register``."""

        def decorator(handler: ToolHandler) -> ToolHandler:
            definition = ToolDefinition(
                name=name,
                description=description,
                input_schema=input_schema or {"type": "object", "properties": {}},
            )
            self.register(definition, handler)
            return handler

        return decorator

    def list_tools(self) -> list[ToolDefinition]:
        return [definition for definition, _ in self._tools.values()]

    # -- transport face -------------------------------------------------
    def send(self, payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """ToolTransport implementation: dict in, dict (or None) out."""
        try:
            request = JsonRpcRequest.from_dict(payload)
        except (ValueError, TypeError) as exc:
            return JsonRpcResponse(
                id=payload.get("id") if isinstance(payload, Mapping) else None,
                error=JsonRpcError(INVALID_REQUEST, str(exc)),
            ).to_dict()
        response = self.handle(request)
        return response.to_dict() if response is not None else None

    def handle(self, request: JsonRpcRequest) -> JsonRpcResponse | None:
        if request.is_notification:
            return None  # notifications are acknowledged by silence
        try:
            result = self._dispatch(request.method, dict(request.params))
        except _ProtocolError as exc:
            return JsonRpcResponse(id=request.id, error=exc.error)
        return JsonRpcResponse(id=request.id, result=result)

    # -- methods ---------------------------------------------------------
    def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            return {
                "protocolVersion": PROTOCOL_VERSION,
                "serverInfo": {"name": self.name},
                "capabilities": {"tools": {}},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [tool.to_dict() for tool in self.list_tools()]}
        if method == "tools/call":
            return self._call_tool(params)
        raise _ProtocolError(JsonRpcError(METHOD_NOT_FOUND, f"unknown method {method!r}"))

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str) or not name:
            raise _ProtocolError(JsonRpcError(INVALID_PARAMS, "tools/call requires a tool 'name'"))
        if not isinstance(arguments, Mapping):
            raise _ProtocolError(JsonRpcError(INVALID_PARAMS, "'arguments' must be an object"))
        entry = self._tools.get(name)
        if entry is None:
            raise _ProtocolError(JsonRpcError(INVALID_PARAMS, f"unknown tool {name!r}"))
        _, handler = entry
        try:
            outcome = handler(dict(arguments))
            json.dumps(outcome)  # result must survive a real wire later
        except Exception as exc:
            return {
                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                "isError": True,
            }
        if isinstance(outcome, str):
            return {"content": [{"type": "text", "text": outcome}], "isError": False}
        return {"structuredContent": outcome, "isError": False}


class _ProtocolError(Exception):
    def __init__(self, error: JsonRpcError) -> None:
        super().__init__(error.message)
        self.error = error


class InMemoryToolClient:
    """Client over any ToolTransport (the in-memory server by default
    in tests; a wire transport can be dropped in unchanged)."""

    def __init__(self, transport: ToolTransport) -> None:
        self._transport = transport
        self._next_id = 1

    def _request(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        request = JsonRpcRequest(method=method, params=params or {}, id=self._next_id)
        self._next_id += 1
        payload = self._transport.send(request.to_dict())
        if payload is None:
            raise ToolCallError(JsonRpcError(INTERNAL_ERROR, "transport returned no response"))
        response = JsonRpcResponse.from_dict(payload)
        if response.id != request.id:
            raise ToolCallError(
                JsonRpcError(
                    INTERNAL_ERROR,
                    f"response id {response.id!r} "
                    f"!= request id {request.id!r}",
                )
            )
        if response.error is not None:
            raise ToolCallError(response.error)
        return response.result

    def _request_dict(
        self, method: str, params: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        result = self._request(method, params)
        if not isinstance(result, dict):
            raise ToolCallError(
                JsonRpcError(INTERNAL_ERROR, f"{method} result not an object")
            )
        return result

    def initialize(self) -> dict[str, Any]:
        return self._request_dict("initialize")

    def ping(self) -> dict[str, Any]:
        return self._request_dict("ping")

    def list_tools(self) -> list[ToolDefinition]:
        result = self._request("tools/list")
        return [ToolDefinition.from_dict(tool) for tool in result.get("tools", [])]

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Returns the result mapping; check ``isError`` for tool failure.
        Protocol failures raise ``ToolCallError``."""
        return self._request_dict(
            "tools/call",
            {"name": name, "arguments": dict(arguments or {})},
        )


class NetworkToolTransport:
    """Honest stub: no socket/HTTP/stdio transport is bundled yet."""

    def __init__(self, endpoint: str) -> None:
        if not endpoint.strip():
            raise ValueError("endpoint is required")
        self.endpoint = endpoint

    def send(self, payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
        raise NotImplementedError(
            "no network tool transport is bundled yet; "
            "use InMemoryToolServer offline or supply a ToolTransport"
        )
