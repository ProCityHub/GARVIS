"""Native chat-completions body for GARVIS (rewire ring, local staging).

ProCityHub / Adrien D. Thomas. Zero vendor imports: standard library
plus garvis_native types/transport only. Speaks the widely-used
chat-completions JSON wire shape to whichever endpoint Adrien
configures; the endpoint is a body, never an identity or authority.
API key read at call time from the named environment variable.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from garvis_native.providers import HttpRequest, HttpResponse, UrllibTransport
from garvis_native.types import (
    AuthenticationError,
    FinishReason,
    Message,
    ModelRequest,
    ModelResponse,
    ProviderResponseError,
    Usage,
)


@dataclass(frozen=True)
class NativeChatConfig:
    base_url: str
    model: str
    api_key_env: str
    timeout_seconds: float = 60.0
    path: str = "/chat/completions"


class NativeChatProvider:
    name = "garvis-native-chat"

    def __init__(self, config, *, transport=None, environ=None):
        self.config = config
        self.model = config.model
        self._transport = transport or UrllibTransport()
        self._environ = os.environ if environ is None else environ

    def complete(self, request: ModelRequest) -> ModelResponse:
        key = self._environ.get(self.config.api_key_env, "").strip()
        if not key:
            raise AuthenticationError(f"{self.config.api_key_env} is not set")
        msgs = [
            {"role": m.role.value if hasattr(m.role, "value") else str(m.role), "content": m.text}
            for m in request.messages
        ]
        body = json.dumps({"model": self.config.model, "messages": msgs}).encode()
        resp: HttpResponse = self._transport(
            HttpRequest(
                method="POST",
                url=self.config.base_url.rstrip("/") + self.config.path,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                body=body,
                timeout_seconds=self.config.timeout_seconds,
            )
        )
        if not 200 <= resp.status < 300:
            raise ProviderResponseError(
                f"provider returned HTTP {resp.status}", status_code=resp.status
            )
        try:
            payload = json.loads(resp.body.decode("utf-8"))
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage") or {}
        except Exception as exc:
            raise ProviderResponseError("malformed chat response") from exc
        return ModelResponse(
            id=str(payload.get("id", "resp_native")),
            model=self.config.model,
            message=Message.assistant(text or " "),
            finish_reason=FinishReason.STOP,
            usage=Usage(
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
            ),
            created_at=0,
        )

    # Shape resilient_runtime's call_model expects: (client, model, messages) -> str
    def chat_text(self, model: str, messages: list[dict]) -> str:
        req = ModelRequest(
            model=model,
            messages=tuple(
                Message(role=_role(m.get("role", "user")), content=_content(m.get("content", "")))
                for m in messages
            ),
        )
        return self.complete(req).output_text


def _role(r):
    from garvis_native.types import Role

    return Role(str(r).lower()) if str(r).lower() in {x.value for x in Role} else Role.USER


def _content(c):
    from garvis_native.types import TextPart

    return (TextPart(text=str(c)),)


def call_native_with_retry(client, model, messages, max_retries=3, sleep=None):
    """Bounded retry, same policy shape as tools.garvis_resilience."""
    import time

    sleep = sleep or time.sleep
    delay = 2.0
    last = None
    for attempt in range(1, max_retries + 1):
        try:
            return client.chat_text(model, messages)
        except Exception as exc:  # noqa: BLE001
            last = exc
            msg = str(exc).lower()
            retriable = any(
                t in msg for t in ("429", "rate", "timeout", "connection", "503", "502")
            )
            if not retriable or attempt == max_retries:
                raise
            sleep(delay)
            delay *= 2
    raise last  # pragma: no cover
