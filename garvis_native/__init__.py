"""GARVIS native kernel package — ProCityHub / Adrien D. Thomas.

Rings 1-5 of the native migration: types, providers, runner/tool loop,
tracing/ledger, realtime/voice/mcp interfaces.
Standard library only, zero vendor imports.
Canonical math: C=O*A^alpha*B^beta, alpha=1/phi, beta=1/phi^2.
"""
from .types import (  # noqa: F401
    AuthenticationError,
    ContextLengthError,
    FinishReason,
    GarvisError,
    ImagePart,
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
    Role,
    StreamErrorEvent,
    StreamEvent,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallCompleted,
    ToolCallDelta,
    ToolChoice,
    ToolDefinition,
    ToolExecutionError,
    ToolResult,
    Usage,
    UsageEvent,
    make_id,
    stream_event_from_dict,
    stream_event_to_dict,
)
from .providers import (  # noqa: F401
    DeterministicLocalProvider,
    HttpProvider,
    HttpProviderConfig,
    HttpRequest,
    HttpResponse,
    NativeCompatResponse,
    Provider,
    Transport,
    UrllibTransport,
)

from .runner import (  # noqa: F401
    Agent, GuardrailDecision, NativeRunner, RunResult, Tool, ToolRegistry, TurnBeat, lattice_c, rsi_next,
)
from .tracing import Ledger, LedgerEntry  # noqa: F401
from .realtime import LoopbackSession, NetworkRealtimeSession, RealtimeConfig, RealtimeEvent, RealtimeSession  # noqa: F401
from .voice import (  # noqa: F401
    AudioChunk, InMemorySpeechToText, InMemoryTextToSpeech, SpeechToText, TextToSpeech, Transcript, VoicePipeline,
)
from .mcp import (  # noqa: F401
    InMemoryToolClient, InMemoryToolServer, JsonRpcError, JsonRpcRequest, JsonRpcResponse, NetworkToolTransport,
)
from .mcp import ToolDefinition as McpToolDefinition  # noqa: F401

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "make_id",
    "Role",
    "FinishReason",
    "ToolChoice",
    "TextPart",
    "ImagePart",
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
    "Provider",
    "NativeCompatResponse",
    "DeterministicLocalProvider",
    "HttpProviderConfig",
    "HttpRequest",
    "HttpResponse",
    "Transport",
    "UrllibTransport",
    "HttpProvider",
    "Agent", "GuardrailDecision", "NativeRunner", "RunResult", "Tool", "ToolRegistry", "TurnBeat",
    "lattice_c", "rsi_next", "Ledger", "LedgerEntry",
    "LoopbackSession", "NetworkRealtimeSession", "RealtimeConfig", "RealtimeEvent", "RealtimeSession",
    "AudioChunk", "InMemorySpeechToText", "InMemoryTextToSpeech", "SpeechToText", "TextToSpeech",
    "Transcript", "VoicePipeline",
    "InMemoryToolClient", "InMemoryToolServer", "JsonRpcError", "JsonRpcRequest", "JsonRpcResponse",
    "NetworkToolTransport", "McpToolDefinition",
]
