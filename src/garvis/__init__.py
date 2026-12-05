"""GARVIS public package.

Native modules do not eagerly load legacy assistant, core or social-media code.
Public compatibility exports remain available on demand.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_ASSISTANT_EXPORTS = {
    "ApprovalRequirement", "GarvisAssistant", "GarvisReply",
    "GarvisResponseError", "RequestAssessment", "assess_request",
}
_CORE_EXPORTS = {
    "AgentCohort", "AgentPrime", "Battery", "DigitalLaw", "DigitalWorld",
    "EnergyField", "Entity", "MemoryMatrix", "SpatialGrid", "SpiritCore",
    "WoodwormAGI",
}

__version__ = "1.1.0"
__author__ = "Adrien D Thomas / ProCityHub"
__description__ = "GARVIS conversational response spine and experimental agent components"

_FACEBOOK_EXPORTS = {
    "FacebookQuantumAPI",
    "FacebookUser",
    "GarvisFacebookAgent",
    "QuantumSocialAnalyzer",
    "SocialMediaPlatform",
    "SocialPost",
}


def __getattr__(name: str) -> Any:
    if name in _ASSISTANT_EXPORTS:
        target = ".assistant"
    elif name in _CORE_EXPORTS:
        target = ".core"
    elif name in _FACEBOOK_EXPORTS:
        target = ".facebook_integration"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(target, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "ApprovalRequirement",
    "GarvisAssistant",
    "GarvisReply",
    "GarvisResponseError",
    "RequestAssessment",
    "assess_request",
    "DigitalLaw",
    "EnergyField",
    "Battery",
    "MemoryMatrix",
    "SpatialGrid",
    "Entity",
    "SpiritCore",
    "DigitalWorld",
    "WoodwormAGI",
    "AgentPrime",
    "AgentCohort",
    "SocialMediaPlatform",
    "SocialPost",
    "FacebookUser",
    "QuantumSocialAnalyzer",
    "FacebookQuantumAPI",
    "GarvisFacebookAgent",
]

