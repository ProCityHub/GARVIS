"""Tests for the GARVIS remote provider bridge (native cutover).

Configuration registers a garvis_native-backed NativeChatProvider as
the module default; no vendor SDK client is built or patched here.
Keys are read from the environment at call time, so the registered
provider carries only the env-var name, never the key value.
"""

from __future__ import annotations

import pytest

from garvis import provider_bridge
from garvis.cli import _check_configuration
from garvis.native_chat import NativeChatProvider


@pytest.fixture(autouse=True)
def _reset_default_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provider_bridge, "_default_provider", None)


def _assert_native_default(
    *, base_url: str, model: str, api_key_env: str
) -> NativeChatProvider:
    provider = provider_bridge.get_default_provider()
    assert isinstance(provider, NativeChatProvider)
    assert provider.config.base_url == base_url
    assert provider.config.model == model
    assert provider.model == model
    assert provider.config.api_key_env == api_key_env
    return provider


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("groq/openai/gpt-oss-20b", "groq"),
        ("grok/grok-4.5", "grok"),
        ("openrouter/openrouter/free", "openrouter"),
        ("compatible/vendor/model", "compatible"),
    ],
)
def test_provider_prefixes(model: str, provider: str) -> None:
    assert provider_bridge.is_openai_compatible_model(model) is True
    assert provider_bridge.provider_name(model) == provider


def test_unknown_prefix_is_not_claimed() -> None:
    assert provider_bridge.is_openai_compatible_model("gpt-5.1") is False


def test_groq_registers_native_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    model = provider_bridge.configure_openai_compatible("groq/openai/gpt-oss-20b")
    assert model == "openai/gpt-oss-20b"
    _assert_native_default(
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-20b",
        api_key_env="GROQ_API_KEY",
    )


def test_openrouter_registers_native_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    model = provider_bridge.configure_openai_compatible("openrouter/openrouter/free")
    assert model == "openrouter/free"
    _assert_native_default(
        base_url="https://openrouter.ai/api/v1",
        model="openrouter/free",
        api_key_env="OPENROUTER_API_KEY",
    )


def test_generic_provider_requires_https(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARVIS_COMPAT_API_KEY", "test-key")
    monkeypatch.setenv("GARVIS_COMPAT_BASE_URL", "http://example.com/v1")
    with pytest.raises(provider_bridge.ProviderConfigurationError):
        provider_bridge.configure_openai_compatible("compatible/vendor/model")
    assert provider_bridge.get_default_provider() is None


def test_generic_provider_accepts_https(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARVIS_COMPAT_API_KEY", "test-key")
    monkeypatch.setenv("GARVIS_COMPAT_BASE_URL", "https://models.example/v1/")
    model = provider_bridge.configure_openai_compatible("compatible/vendor/model")
    assert model == "vendor/model"
    _assert_native_default(
        base_url="https://models.example/v1",
        model="vendor/model",
        api_key_env="GARVIS_COMPAT_API_KEY",
    )


def test_cli_accepts_configured_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert _check_configuration("groq/openai/gpt-oss-20b") is None


def test_cli_rejects_unconfigured_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    error = _check_configuration("openrouter/openrouter/free")
    assert error is not None
    assert "OPENROUTER_API_KEY" in error


def test_grok_registers_native_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-xai-key")
    model = provider_bridge.configure_openai_compatible("grok/grok-4.5")
    assert model == "grok-4.5"
    _assert_native_default(
        base_url="https://api.x.ai/v1",
        model="grok-4.5",
        api_key_env="XAI_API_KEY",
    )


def test_grok_and_groq_do_not_cross_match() -> None:
    """One letter apart, two different companies. They must not collide."""

    assert provider_bridge.provider_name("grok/grok-4.5") == "grok"
    assert provider_bridge.provider_name("groq/openai/gpt-oss-20b") == "groq"
    assert provider_bridge.required_api_key_environment("grok/grok-4.5") == "XAI_API_KEY"
    assert provider_bridge.required_api_key_environment("groq/openai/gpt-oss-20b") == "GROQ_API_KEY"


def test_grok_requires_a_model_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty model id is still claimed by grok/, so the error is specific."""

    monkeypatch.setenv("XAI_API_KEY", "test-xai-key")
    assert provider_bridge.is_openai_compatible_model("grok/") is True
    with pytest.raises(provider_bridge.ProviderConfigurationError):
        provider_bridge.configure_openai_compatible("grok/")
    assert provider_bridge.get_default_provider() is None


def test_cli_rejects_unconfigured_grok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    error = _check_configuration("grok/grok-4.5")
    assert error is not None
    assert "XAI_API_KEY" in error


def test_cli_accepts_configured_grok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert _check_configuration("grok/grok-4.5") is None


def test_no_vendor_sdk_hooks_remain() -> None:
    """The cutover bridge registers a native provider, not a vendor client."""

    assert not hasattr(provider_bridge, "AsyncOpenAI")
    assert not hasattr(provider_bridge, "set_default_openai_client")
    assert not hasattr(provider_bridge, "set_default_openai_api")
    assert not hasattr(provider_bridge, "set_tracing_disabled")
    # Back-compat alias still resolves to the native configure path.
    assert provider_bridge.configure_openai_compatible is provider_bridge.configure_provider
