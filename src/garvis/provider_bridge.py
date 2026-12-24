"""Remote inference-provider bridge for GARVIS — native rewire ring.

ProCityHub / Adrien D. Thomas. Same public API as the previous
provider_bridge, zero vendor imports: configuration now builds a
garvis_native-backed NativeChatProvider and registers it as the
module default instead of configuring a vendor SDK. Keys from env
only; configuration performs no network call.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

from .native_chat import NativeChatConfig, NativeChatProvider

__all__ = [
    "ProviderConfigurationError",
    "ProviderSpec",
    "configure_openai_compatible",
    "configure_provider",
    "get_default_provider",
    "is_openai_compatible_model",
    "provider_configuration_error",
    "provider_name",
    "required_api_key_environment",
]


class ProviderConfigurationError(RuntimeError):
    """Raised when a requested remote provider is not safely configured."""


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    prefix: str
    base_url: str
    api_key_environment: str


_PROVIDER_SPECS = {
    "groq": ProviderSpec("groq", "groq/", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "grok": ProviderSpec("grok", "grok/", "https://api.x.ai/v1", "XAI_API_KEY"),
    "openrouter": ProviderSpec(
        "openrouter", "openrouter/", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"
    ),
    "compatible": ProviderSpec("compatible", "compatible/", "", "GARVIS_COMPAT_API_KEY"),
}
_default_provider: NativeChatProvider | None = None


def _split_model(model):
    if not isinstance(model, str):
        return None
    clean = model.strip()
    lowered = clean.casefold()
    for spec in _PROVIDER_SPECS.values():
        if lowered.startswith(spec.prefix):
            bare = clean[len(spec.prefix) :].strip()
            if not bare:
                raise ProviderConfigurationError(f"{spec.name} model identifier is empty")
            return spec, bare
    return None


def is_openai_compatible_model(model) -> bool:
    try:
        return _split_model(model) is not None
    except ProviderConfigurationError:
        return True


def provider_name(model):
    r = _split_model(model)
    return r[0].name if r else None


def required_api_key_environment(model):
    r = _split_model(model)
    return r[0].api_key_environment if r else None


def _compatible_base_url(spec):
    if spec.name != "compatible":
        return spec.base_url
    base_url = os.getenv("GARVIS_COMPAT_BASE_URL", "").strip()
    if not base_url:
        raise ProviderConfigurationError("GARVIS_COMPAT_BASE_URL is not set for compatible/ models")
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ProviderConfigurationError("GARVIS_COMPAT_BASE_URL must be an absolute HTTPS URL")
    if parsed.username or parsed.password:
        raise ProviderConfigurationError("GARVIS_COMPAT_BASE_URL must not contain credentials")
    return base_url.rstrip("/")


def _resolved_configuration(model):
    r = _split_model(model)
    if r is None:
        raise ProviderConfigurationError(f"model is not handled by the provider bridge: {model}")
    spec, bare = r
    if not os.getenv(spec.api_key_environment, "").strip():
        raise ProviderConfigurationError(
            f"{spec.api_key_environment} is not set for {spec.name} provider"
        )
    return spec, bare, _compatible_base_url(spec)


def provider_configuration_error(model):
    if not isinstance(model, str):
        return None
    try:
        _resolved_configuration(model)
    except ProviderConfigurationError as e:
        return str(e)
    return None


def configure_provider(model: str) -> str:
    """Build/register the native provider; return bare model ID."""
    global _default_provider
    spec, bare, base_url = _resolved_configuration(model)
    _default_provider = NativeChatProvider(
        NativeChatConfig(base_url=base_url, model=bare, api_key_env=spec.api_key_environment)
    )
    return bare


# Back-compat name for existing callers (assistant.py, cli.py).
configure_openai_compatible = configure_provider


def get_default_provider():
    return _default_provider
