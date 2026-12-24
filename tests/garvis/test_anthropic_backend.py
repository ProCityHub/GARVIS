"""Tests for the Anthropic backend (native cutover).

Configuration registers a garvis_native-backed NativeChatProvider as
the module default against the configured endpoint; no vendor SDK
client is built or patched here. The key is read from the
environment at call time, so the provider carries only the env-var
name, never the key value.
"""

from __future__ import annotations

import inspect

import pytest

import garvis.anthropic_backend as ab
from garvis.anthropic_backend import (
    ANTHROPIC_BASE_URL,
    AnthropicConfigurationError,
    configure_anthropic,
    get_default_provider,
    is_anthropic_model,
)
from garvis.native_chat import NativeChatProvider


@pytest.fixture(autouse=True)
def _reset_default_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ab, "_default_provider", None)


def test_model_detection() -> None:
    assert is_anthropic_model("anthropic/claude-sonnet-4-6") is True
    assert is_anthropic_model("claude-sonnet-4-6") is True
    assert is_anthropic_model("Claude-Opus-4-8") is True
    assert is_anthropic_model("gpt-5.1") is False
    assert is_anthropic_model("litellm/anthropic/claude-sonnet-4-6") is False
    assert is_anthropic_model(None) is False


def test_configure_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(AnthropicConfigurationError, match="ANTHROPIC_API_KEY"):
        configure_anthropic("anthropic/claude-sonnet-4-6")
    assert get_default_provider() is None


def test_configure_registers_native_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")

    bare = configure_anthropic("anthropic/claude-sonnet-4-6")
    assert bare == "claude-sonnet-4-6"

    provider = get_default_provider()
    assert isinstance(provider, NativeChatProvider)
    assert provider.config.base_url == ANTHROPIC_BASE_URL
    assert provider.config.base_url.startswith("https://api.anthropic.com/v1")
    assert provider.config.model == "claude-sonnet-4-6"
    assert provider.model == "claude-sonnet-4-6"
    assert provider.config.api_key_env == "ANTHROPIC_API_KEY"


def test_configure_keeps_bare_claude_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    assert configure_anthropic("claude-sonnet-4-6") == "claude-sonnet-4-6"
    provider = get_default_provider()
    assert isinstance(provider, NativeChatProvider)
    assert provider.config.model == "claude-sonnet-4-6"


def test_no_vendor_sdk_hooks_remain() -> None:
    """The cutover backend registers a native provider, not a vendor client."""

    assert not hasattr(ab, "AsyncOpenAI")
    assert not hasattr(ab, "set_default_openai_client")
    assert not hasattr(ab, "set_default_openai_api")
    assert not hasattr(ab, "set_tracing_disabled")


def test_assistant_routes_anthropic_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import garvis.assistant as assistant_mod

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    seen: dict[str, str] = {}

    def fake_configure(model: str) -> str:
        seen["model"] = model
        return "claude-sonnet-4-6"

    monkeypatch.setattr(assistant_mod, "configure_anthropic", fake_configure)
    a = assistant_mod.GarvisAssistant(model="anthropic/claude-sonnet-4-6", persist_memory=False)
    assert a.model == "claude-sonnet-4-6"
    assert seen["model"] == "anthropic/claude-sonnet-4-6"


def test_assistant_openai_models_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    import garvis.assistant as assistant_mod

    def boom(model: str) -> str:
        raise AssertionError("must not configure anthropic for openai models")

    monkeypatch.setattr(assistant_mod, "configure_anthropic", boom)
    a = assistant_mod.GarvisAssistant(model="gpt-5.1", persist_memory=False)
    assert a.model == "gpt-5.1"


def test_cli_check_configuration_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    from garvis.cli import _check_configuration

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    err = _check_configuration("anthropic/claude-sonnet-4-6")
    assert err is not None and "ANTHROPIC_API_KEY" in err
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    assert _check_configuration("anthropic/claude-sonnet-4-6") is None


def test_cli_check_configuration_openai_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from garvis.cli import _check_configuration

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GARVIS_MODEL", raising=False)
    err = _check_configuration(None)
    assert err is not None and "OPENAI_API_KEY" in err
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    assert _check_configuration(None) is None


def test_cli_check_configuration_litellm_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    from garvis.cli import _check_configuration

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert _check_configuration("litellm/anthropic/claude-sonnet-4-6") is None


def test_no_key_material_in_module_source() -> None:
    src = inspect.getsource(ab)
    assert "sk-ant" not in src and "sk-proj" not in src
