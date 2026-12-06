"""Bounded evidence organ handlers; architect Adrien D. Thomas / ProCityHub.
Local research only. No release, external execution, or truth authority.
"""
import hashlib
import hmac
import json
import math
import time

from .directive666_organs import next_stage

MAX_RAW_BYTES = 65536
DOMAIN = b"GARVIS-D666-EVIDENCE-V1\x00"


def skeletal(value):
    """Canonical transport representation (not a scientific truth assertion)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def integumentary(key, purpose, packet, signature):
    """Authenticate a role packet against a trusted local HMAC key."""
    expected = hmac.new(key, DOMAIN + purpose.encode("ascii") + b"\x00" +
                        skeletal(packet), hashlib.sha256).hexdigest()
    return isinstance(signature, str) and signature.isascii() and hmac.compare_digest(expected, signature)


def digestive(raw):
    """Parse exact bounded measurement bytes; reject duplicate keys/nonfinite values."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError("nonfinite JSON constant")

    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_RAW_BYTES:
        raise ValueError("invalid measurement size")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                       parse_constant=invalid_constant)
    if not isinstance(value, dict) or set(value) != {"target", "unit", "method", "conditions", "value"}:
        raise ValueError("invalid measurement fields")
    if not finite_number(value["value"]):
        raise ValueError("invalid measured value")
    skeletal(value)  # Also reject nested nonfinite numbers.
    return value


def endocrine(contract, observers, reviewers):
    """Validate explicitly supplied measurement conditions; no default tolerances."""
    keys = {"target", "unit", "method", "conditions", "absolute_tolerance", "source", "reviewer"}
    if not isinstance(contract, dict) or set(contract) != keys:
        raise ValueError("invalid measurement contract")
    if contract["target"] != "coherence":
        raise ValueError("only the explicitly defined coherence target is supported")
    if any(not isinstance(contract[k], str) or not contract[k].strip()
           for k in ("unit", "method", "source", "reviewer")):
        raise ValueError("missing source, reviewer, unit or method")
    if (contract["source"] not in observers or contract["reviewer"] not in reviewers or
            contract["source"] == contract["reviewer"]):
        raise ValueError("distinct configured observer and reviewer required")
    if not isinstance(contract["conditions"], dict) or not contract["conditions"]:
        raise ValueError("explicit measurement conditions required")
    tolerance = contract["absolute_tolerance"]
    if not finite_number(tolerance) or tolerance < 0:
        raise ValueError("explicit nonnegative finite tolerance required")
    return json.loads(skeletal(contract))


def muscular():
    """Prepare a read-only observation request; never execute an external action."""
    return {"kind": "READ_ONLY_OBSERVATION_REQUEST", "executed": False,
            "execution_authorized": False}


def nervous(history, stage):
    if next_stage(history) != stage:
        raise ValueError("unexpected heartbeat stage")


def respiratory():
    """Capture actual local wall and monotonic clock readings."""
    return time.time_ns(), time.monotonic_ns()


def cardiovascular(db, row):
    """Persist one routed evidence signal in the caller's transaction."""
    db.execute("INSERT INTO evidence_signals VALUES (?,?,?,?,?,?,?,?,?)", row)


def urinary(db, stream, version, value, cycle, learn_digest):
    """Advance existing state only through a compare-and-swap, never delete evidence."""
    result = db.execute("UPDATE evidence_states SET value=?, version=version+1, last_cycle=?, last_digest=? WHERE stream=? AND version=?",
                        (value, cycle, learn_digest, stream, version))
    if result.rowcount != 1:
        raise ValueError("stale state revision")


def immune_lymphatic(predicted, contract, measurement):
    """Compare an authenticated measurement under frozen conditions."""
    if measurement is None:
        return {"comparable": False, "error": None, "within_tolerance": None,
                "reason": "MISSING_OR_INVALID_OBSERVATION"}
    for field in ("target", "unit", "method", "conditions"):
        if skeletal(measurement[field]) != skeletal(contract[field]):
            return {"comparable": False, "error": None, "within_tolerance": None,
                    "reason": "CONTRACT_MISMATCH:" + field}
    try:
        error = abs(measurement["value"] - predicted)
    except OverflowError:
        error = None
    if not finite_number(error):
        return {"comparable": False, "error": None, "within_tolerance": None,
                "reason": "NONREPRESENTABLE_DIFFERENCE"}
    return {"comparable": True, "error": error,
            "within_tolerance": error <= contract["absolute_tolerance"], "reason": "COMPARED"}


def reproductive(records):
    """Prepare a local integrity manifest, not release authorization."""
    return {"status": "LOCAL_MANIFEST_ONLY", "release_authorized": False,
            "record_count": len(records), "head_digest": records[-1]["digest"] if records else None,
            "manifest_sha256": digest(skeletal(records))}
