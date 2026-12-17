"""Pure helper subset of ProSyncAI v0.8 core; no writable ledger."""

import hashlib
import json
import math

from garvis.article_xix_math import ALPHA as ALPHA, BETA as BETA, PHI as PHI, lattice_c

STAGES = ("RAW_PRE", "PREDICT", "ACT", "RAW_POST", "DIFF", "VERIFY", "LEARN")

SIGNALS = {
    "authentication_anomaly",
    "unexpected_permission",
    "integrity_mismatch",
    "synthetic_monitoring_indicator",
}

CATEGORIES = {"REVIEW", "NO_ALERT"}

IDENTITY = {
    "project": "ProCityHub",
    "creator": "Adrien D. Thomas",
    "product": "ProSyncAI Cybersecurity",
    "agent": "GARVIS AEGIS / SENTINEL",
    "architecture": "Genesis X / OAB / Hypercube Heartbeat",
    "consciousness": "NOT_ESTABLISHED",
    "capabilities": [
        "offline synthetic detection",
        "local evidence",
        "recommendations",
    ],
    "external_actions": "DENIED",
    "scriptural_reference": "Jeremiah 16:21 (theological inspiration, not a claim of human divinity)",
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def positive(x):
    try:
        return type(x) in (int, float) and math.isfinite(x) and x > 0
    except (OverflowError, ValueError):
        return False


def coherence(oab):
    if (
        not isinstance(oab, dict)
        or set(oab) != {"O", "A", "B"}
        or not all(positive(x) for x in oab.values())
    ):
        return None
    try:
        c = lattice_c(oab["O"], oab["A"], oab["B"])
        return c if positive(c) else None
    except (OverflowError, ValueError):
        return None


def rsi_candidate(previous, c, verdict):
    if verdict != "PASS" or not positive(previous) or not positive(c):
        return None
    try:
        result = previous**BETA * c**ALPHA
        return result if positive(result) else None
    except (OverflowError, ValueError):
        return None


def learn(previous, c, verdict):
    if previous is not None and not positive(previous):
        raise ValueError("RSI must be a finite positive measurement or absent")
    result = rsi_candidate(previous, c, verdict)
    return previous if result is None else result


def validate_event(event):
    if (
        not isinstance(event, dict)
        or set(event) != {"source", "signals"}
        or event["source"] != "SYNTHETIC_FIXTURE"
    ):
        raise ValueError("Only synthetic fixture events with exact schema are accepted")
    signals = event["signals"]
    if (
        not isinstance(signals, list)
        or len(signals) > len(SIGNALS)
        or any(type(s) is not str or s not in SIGNALS for s in signals)
        or len(set(signals)) != len(signals)
    ):
        raise ValueError("Invalid signal list")
    return {"source": "SYNTHETIC_FIXTURE", "signals": sorted(signals)}


def predict(event):
    return "REVIEW" if event["signals"] else "NO_ALERT"
