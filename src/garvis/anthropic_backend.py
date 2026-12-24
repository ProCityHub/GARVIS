"""Remote backend for GARVIS — native rewire ring.

Same public API as the previous anthropic_backend, zero vendor
imports: builds a garvis_native-backed NativeChatProvider against
the configured endpoint. Key from env only, never logged.
Authorship: Adrien D. Thomas / ProCityHub.
"""

from __future__ import annotations

import os

from .native_chat import NativeChatConfig, NativeChatProvider

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1/"
_default_provider = None


class AnthropicConfigurationError(RuntimeError):
    """Raised when this mode is requested without valid configuration."""


def is_anthropic_model(model: object) -> bool:
    if not isinstance(model, str):
        return False
    name = model.strip().lower()
    return name.startswith("anthropic/") or name.startswith("claude")


def configure_anthropic(model: str) -> str:
    global _default_provider
    if not os.getenv("ANTHROPIC_API_KEY", "").strip():
        raise AnthropicConfigurationError(
            "ANTHROPIC_API_KEY is not set. Add it to your environment "
            "(e.g. ~/.secrets/anthropic.env, chmod 600, never committed) "
            "before running GARVIS on an Anthropic model."
        )
    bare = model.strip()
    if bare.lower().startswith("anthropic/"):
        bare = bare[len("anthropic/") :]
    _default_provider = NativeChatProvider(
        NativeChatConfig(base_url=ANTHROPIC_BASE_URL, model=bare, api_key_env="ANTHROPIC_API_KEY")
    )
    return bare


def get_default_provider():
    return _default_provider
