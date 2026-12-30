import re
from datetime import date, datetime, timezone
from typing import Any

NS = re.compile(r"^[a-z0-9-]+/[a-z0-9-]+@v[0-9]+$")
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2}))?$")
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
REQ = [
    "namespace",
    "issuer_id",
    "subject_id",
    "head",
    "base",
    "scope",
    "sequence",
    "status",
    "evidence_refs",
    "issued_at",
    "expires_at",
]
STR = [
    "namespace",
    "issuer_id",
    "subject_id",
    "head",
    "base",
    "scope",
    "status",
    "issued_at",
    "expires_at",
]
TRANS = {
    "open": {"attested", "revoked", "superseded", "unknown"},
    "attested": {"revoked", "superseded", "unknown"},
    "revoked": {"unknown"},
    "superseded": {"unknown"},
    "unknown": {"attested"},
}


def _dt(v):
    if not isinstance(v, str) or not ISO.match(v):
        return None
    try:
        x = datetime.fromisoformat(v.replace("Z", "+00:00"))
        return x if x.tzinfo else x.replace(tzinfo=timezone.utc)
    except Exception:
        try:
            d = date.fromisoformat(v)
            return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
        except Exception:
            return None


def _d(v):
    if not isinstance(v, str) or not DAY.match(v):
        return None
    try:
        return date.fromisoformat(v)
    except Exception:
        return None


def _exact(v):
    return isinstance(v, str) and bool(v.strip()) and v == v.strip()


def validate(
    r,
    head=None,
    base=None,
    prior=None,
    prior_sequence=None,
    now=None,
    trusted_issuers=None,
    signature_verifier=None,
    prior_evidence_refs=None,
):
    if not isinstance(r, dict):
        return ("unknown", ["type:record"])
    reasons = ["missing:" + k for k in REQ if k not in r]
    if reasons:
        return ("unknown", reasons)
    for k in STR:
        if not _exact(r[k]):
            reasons.append("type:" + k)
    if isinstance(r["namespace"], str) and not NS.match(r["namespace"]):
        reasons.append("namespace")
    if not isinstance(head, str) or not head:
        reasons.append("missing-expected-head")
    elif r["head"] != head:
        reasons.append("stale-head")
    if not isinstance(base, str) or not base:
        reasons.append("missing-expected-base")
    elif r["base"] != base:
        reasons.append("stale-base")
    status = r["status"] if isinstance(r["status"], str) else None
    if status not in TRANS:
        reasons.append("status")
    if prior is not None:
        if (
            not isinstance(prior, str)
            or prior not in TRANS
            or status not in TRANS.get(prior, set())
        ):
            reasons.append("transition")
    reasons.append("prior-required") if prior is None and status != "open" else None
    reasons.append("genesis-sequence") if status == "open" and r["sequence"] != 0 else None
    seq_ok = (
        isinstance(r["sequence"], int)
        and not isinstance(r["sequence"], bool)
        and r["sequence"] >= 0
    )
    reasons.append("sequence") if not seq_ok else None
    reasons.append("missing-prior-sequence") if prior_sequence is None and not (
        status == "open" and r["sequence"] == 0
    ) else None
    if prior_sequence is not None and (
        not isinstance(prior_sequence, int)
        or isinstance(prior_sequence, bool)
        or not seq_ok
        or r["sequence"] <= prior_sequence
    ):
        reasons.append("sequence-monotonic")
    elif prior_sequence is not None and seq_ok and r["sequence"] != prior_sequence + 1:
        reasons.append("sequence-gap")
    issued, expires, current = _dt(r["issued_at"]), _dt(r["expires_at"]), _dt(now)
    if not issued:
        reasons.append("issued_at")
    if not expires:
        reasons.append("expires_at")
    if issued and expires and expires <= issued:
        reasons.append("invalid-validity-window")
    if not current:
        reasons.append("missing-now")
    elif expires and expires <= current:
        reasons.append("expired")
    elif issued and issued > current:
        reasons.append("issued-in-future")
    ev = r["evidence_refs"]
    if not isinstance(ev, list):
        reasons.append("type:evidence_refs")
    elif not ev:
        reasons.append("no-evidence")
        if not _exact(r.get("no_evidence_reason")):
            reasons.append("empty-evidence")
    else:
        if "no_evidence_reason" in r:
            reasons.append("unexpected-no-evidence-reason")
        seen: set[tuple[object, ...]] = set()
        for item in ev:
            if (
                not isinstance(item, dict)
                or any(not _exact(item.get(k)) for k in ("source", "head", "date", "provenance"))
                or not _d(item.get("date"))
            ):
                reasons.append("evidence-item")
                continue
            if item["head"] != r["head"]:
                reasons.append("evidence-head-mismatch")
            if issued and _d(item["date"]) > issued.date():
                reasons.append("evidence-date-after-issued")
            key = (item["source"], item["head"], item["date"], item["provenance"])
            short = key[:2]
            if key in seen:
                reasons.append("duplicate-evidence")
            elif short in seen:
                reasons.append("conflicting-evidence")
            seen.add(key)
            seen.add(short)
    if prior == "unknown" and status == "attested":
        if not isinstance(prior_evidence_refs, list):
            reasons.append("prior-evidence-required")
        elif isinstance(ev, list) and all(x in prior_evidence_refs for x in ev):
            reasons.append("new-evidence-required")
    if trusted_issuers is None or isinstance(trusted_issuers, (str, bytes, dict)):
        reasons.append("authority-unknown")
    else:
        try:
            if r["issuer_id"] not in trusted_issuers:
                reasons.append("untrusted-issuer")
        except Exception:
            reasons.append("authority-unknown")
    if signature_verifier is None:
        reasons.append("crypto-unknown")
    else:
        try:
            if signature_verifier(r) is not True:
                reasons.append("signature")
        except Exception:
            reasons.append("verifier-error")
    return ("pass" if not reasons else "unknown", sorted(set(reasons)))


def resolve_status(records):
    if not isinstance(records, list) or not records:
        return ("unknown", ["empty"])
    for r in records:
        if (
            not isinstance(r, dict)
            or not _exact(r.get("issuer_id"))
            or not isinstance(r.get("status"), str)
            or r["status"] not in TRANS
            or not isinstance(r.get("sequence"), int)
            or isinstance(r.get("sequence"), bool)
            or r["sequence"] < 0
        ):
            return ("unknown", ["malformed-record"])
    if len({r["issuer_id"] for r in records}) != 1:
        return ("unknown", ["conflicting-issuers"])
    for k in ("namespace", "subject_id", "head", "base"):
        if any(k in r for r in records) and (
            any(not _exact(r.get(k)) for r in records) or len({r[k] for r in records}) != 1
        ):
            return ("unknown", ["conflicting-identity"])
    seqs = sorted({r["sequence"] for r in records})
    if seqs != list(range(seqs[-1] + 1)):
        return ("unknown", ["sequence-gap"])
    by: dict[int, dict[str, Any]] = {}
    for r in records:
        if r["sequence"] in by and by[r["sequence"]] != r:
            return ("unknown", ["sequence-tie"])
        by[r["sequence"]] = r
    if by[0]["status"] != "open":
        return ("unknown", ["genesis-status"])
    for i in range(1, len(seqs)):
        if by[i]["status"] not in TRANS[by[i - 1]["status"]]:
            return ("unknown", ["transition"])
    return (by[seqs[-1]]["status"], [])


def validate_receipt(r):
    req = [
        "directive",
        "status",
        "result",
        "evidence",
        "deviation",
        "open_items",
        "next_action",
        "date",
        "rejected",
        "deferred",
        "expected",
        "observed",
    ]
    if not isinstance(r, dict):
        return ("unknown", ["type:receipt"])
    reasons = ["missing:" + k for k in req if k not in r]
    if reasons:
        return ("unknown", reasons)
    for k in ("directive", "status", "result", "deviation", "next_action"):
        if not _exact(r[k]):
            reasons.append("type:" + k)
    if not isinstance(r.get("status"), str) or r["status"] not in {
        "open",
        "complete",
        "unknown",
        "blocked",
    }:
        reasons.append("status")
    for k in ("open_items", "rejected", "deferred"):
        if not isinstance(r[k], list) or any(not _exact(x) for x in r[k]):
            reasons.append("type:" + k)
    if not isinstance(r["evidence"], list):
        reasons.append("type:evidence")
    elif not r["evidence"]:
        reasons.append("empty-evidence")
    else:
        for x in r["evidence"]:
            if (
                not isinstance(x, dict)
                or any(not _exact(x.get(k)) for k in ("source", "head", "date", "provenance"))
                or not _d(x.get("date"))
            ):
                reasons.append("evidence-item")
    if r["status"] == "complete" and isinstance(r.get("open_items"), list) and r["open_items"]:
        reasons.append("complete-with-open-items")
    reasons.append("date") if not _d(r["date"]) else None
    if any(
        not isinstance(r[k], dict)
        or any(not _exact(r[k].get(x)) for x in ("head", "base", "status"))
        for k in ("expected", "observed")
    ):
        reasons.append("expected-observed")
    elif r["expected"] != r["observed"]:
        reasons.append("expected-observed-mismatch")
    return ("pass" if not reasons else "unknown", sorted(set(reasons)))
