"""Unified organ architecture, Adrien D. Thomas / ProCityHub.

Body source: ProCityHub/procityhub@e85a28761ddfc68eb8e8f11e7f7a746602f290e4
garvis-body/src/modules/organService.js (BASE44_001).
Mappings are Directive 666 design contracts, not execution or permission.
"""
from types import MappingProxyType
from .directive666_organs import ORGANS, STAGES
from .prime_oab_reciprocal import PHASE_NAMES
from .directive666_routing import route

BODY_ORGANS = MappingProxyType({
    "EAR": ("integumentary", "nervous", "digestive"),
    "MOUTH": ("muscular", "nervous"),
    "EYE": ("integumentary", "nervous", "digestive"),
    "MEMORY": ("skeletal", "cardiovascular", "urinary"),
    "PROPRIOCEPTION": ("respiratory", "integumentary", "nervous"),
    "HAND": ("muscular", "skeletal", "immune_lymphatic"),
    "VOICE_GATE": ("endocrine", "integumentary"),
    "BRAIN": ("nervous", "skeletal", "digestive"),
    "WILL": ("nervous", "endocrine", "muscular"),
    "JUDGMENT": ("immune_lymphatic", "nervous"),
})
BODY_SOURCE_STATUS = MappingProxyType({
    name: ("ABSENT" if name in ("BRAIN", "WILL", "JUDGMENT") else "IMPLEMENTED")
    for name in BODY_ORGANS
})
# Release is a separate governed lifecycle, not a body-organ action.
RELEASE_SYSTEMS = ("reproductive",)
PHASE_LINKS = MappingProxyType({
    "RECEIVE": ("RAW_PRE",),
    "SEGMENT": ("RAW_PRE",),
    "PREDICT": ("PREDICT",),
    "VERIFY": ("PREDICT",),
    "SIMULATE": ("PREDICT",),
    "PLAN": ("PREDICT",),
    "OUTPUT": ("ACT",),
    "FEEDBACK": ("RAW_POST", "DIFF", "VERIFY"),
    "CONSOLIDATE": ("LEARN",),
})


def validate_contract():
    if len(BODY_ORGANS) != 10 or len(ORGANS) != 11:
        raise ValueError("registry size mismatch")
    systems = {s for values in BODY_ORGANS.values() for s in values}
    if systems | set(RELEASE_SYSTEMS) != set(ORGANS):
        raise ValueError("supporting system coverage mismatch")
    if tuple(PHASE_LINKS) != PHASE_NAMES:
        raise ValueError("cognitive phase mismatch")
    ordered = tuple(dict.fromkeys(s for values in PHASE_LINKS.values() for s in values))
    if ordered != STAGES:
        raise ValueError("evidence stage mismatch")


def route_body(stage, history, payload):
    """Return intended recipients only; never claim a body invocation."""
    systems = route(stage, history, payload)
    return {
        "systems": systems,
        "body_candidates": tuple(name for name, links in BODY_ORGANS.items()
                                 if set(links).intersection(systems)),
        "invoked": (),
        "execution_authorized": False,
    }
