"""Evidence verifier v1.

Methods are file exists, substring match, and SHA-256 match. If the evidence
cannot be opened, the result is ``cannot determine``. There is no truth score.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from garvis.lattice_contract import validate_verifier_result

from .cli_process import CommandSpec, parse_json_document, run_process

CANNOT_DETERMINE = "cannot determine"


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    method: str
    checked_at: str
    summary: str
    evidence_ptr: str | None
    reason: str
    route: str = "local"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _undetermined(evidence_ptr: str | None) -> VerificationResult:
    return VerificationResult(
        ok=False,
        method="unopened",
        checked_at=_now(),
        summary=CANNOT_DETERMINE,
        evidence_ptr=evidence_ptr,
        reason=CANNOT_DETERMINE,
    )


def _resolve(evidence_ptr: str, root: Path) -> Path | None:
    raw = Path(evidence_ptr)
    candidate = raw if raw.is_absolute() else root / raw
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return resolved


def verify_claim(
    claim: str,
    evidence_ptr: str | None,
    *,
    root: Path,
    expect_substring: str | None = None,
    expect_sha256: str | None = None,
) -> VerificationResult:
    """Open ``evidence_ptr`` under ``root`` and check it, or say we cannot."""

    del claim
    if not evidence_ptr:
        return _undetermined(None)
    path = _resolve(evidence_ptr, root)
    if path is None:
        return _undetermined(evidence_ptr)
    try:
        if not path.is_file():
            return _undetermined(evidence_ptr)
        data = path.read_bytes()
    except OSError:
        return _undetermined(evidence_ptr)

    checked_at = _now()
    pointer = str(path)
    if expect_sha256:
        digest = sha256(data).hexdigest()
        ok = digest.lower() == expect_sha256.strip().lower()
        return VerificationResult(
            ok=ok,
            method="sha256",
            checked_at=checked_at,
            summary="sha256 match" if ok else "sha256 mismatch",
            evidence_ptr=pointer,
            reason="sha256 match" if ok else "sha256 mismatch",
        )
    if expect_substring is not None:
        text = data.decode("utf-8", errors="replace")
        ok = expect_substring in text
        return VerificationResult(
            ok=ok,
            method="substring",
            checked_at=checked_at,
            summary="substring match" if ok else "substring mismatch",
            evidence_ptr=pointer,
            reason="substring match" if ok else "substring mismatch",
        )
    return VerificationResult(
        ok=True,
        method="file_exists",
        checked_at=checked_at,
        summary="file exists",
        evidence_ptr=pointer,
        reason="file exists",
    )


def _claim_document(
    claim: str,
    evidence_ptr: str | None,
    *,
    expect_substring: str | None,
    expect_sha256: str | None,
) -> dict[str, object]:
    if not evidence_ptr:
        return {"claim": claim, "evidence": []}
    if expect_sha256:
        check = "sha256"
        expected: object = expect_sha256
    elif expect_substring is not None:
        check = "substring"
        expected = expect_substring
    else:
        check = "exists"
        expected = None
    item: dict[str, object] = {"path_or_url": evidence_ptr, "check": check}
    if expected is not None:
        item["expected"] = expected
    return {"claim": claim, "evidence": [item]}


def _thunderbird_observed(evidence: object) -> bool:
    """True when a check recorded an observation, not only an attempted method."""

    if not isinstance(evidence, list):
        return False
    for item in evidence:
        if isinstance(item, dict) and item.get("observed") is not None:
            return True
    return False


def _from_thunderbird(document: dict[str, object], evidence_ptr: str | None) -> VerificationResult | None:
    if validate_verifier_result(document):
        return None
    status = document.get("status")
    method = document.get("method")
    if not isinstance(method, str) or not method:
        return None
    if status == "ok":
        summary = "file exists" if method == "exists" else f"{method} match"
        ok = True
        reason = summary
    elif status == "fail":
        summary = f"{method} mismatch"
        ok = False
        reason = summary
    elif status == "cannot_determine":
        summary = CANNOT_DETERMINE
        ok = False
        reason = CANNOT_DETERMINE
        if not _thunderbird_observed(document.get("evidence")):
            method = "unopened"
    else:
        return None
    return VerificationResult(
        ok=ok,
        method=method,
        checked_at=_now(),
        summary=summary,
        evidence_ptr=evidence_ptr,
        reason=reason,
        route="thunderbird",
    )


def _thunderbird_one(
    claim: str,
    evidence_ptr: str | None,
    *,
    root: Path,
    expect_substring: str | None,
    expect_sha256: str | None,
    command: CommandSpec,
) -> VerificationResult | None:
    document = _claim_document(
        claim,
        evidence_ptr,
        expect_substring=expect_substring,
        expect_sha256=expect_sha256,
    )
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="lattice-claims-",
        suffix=".json",
        delete=False,
    )
    path = handle.name
    try:
        json.dump([document], handle)
        handle.close()
        finished = run_process(
            command,
            ("--claims", path, "--json", "--root", str(root)),
        )
    finally:
        handle.close()
        try:
            os.unlink(path)
        except OSError:
            pass
    status, payload, _detail = parse_json_document(
        finished,
        accept_codes=frozenset({0, 1, 3}),
    )
    if status != "ok" or not isinstance(payload, list) or len(payload) != 1:
        return None
    item = payload[0]
    if not isinstance(item, dict):
        return None
    return _from_thunderbird(item, evidence_ptr)


def check_claim(
    claim: str,
    evidence_ptr: str | None,
    *,
    root: Path,
    expect_substring: str | None = None,
    expect_sha256: str | None = None,
    command: CommandSpec | None = None,
) -> VerificationResult:
    """Ask THUNDERBIRD when a command is configured, and fall back locally.

    The fallback result is labeled ``fallback``. A failed or schema-invalid
    CLI reply is not turned into a passing check.
    """

    if command is not None:
        remote = _thunderbird_one(
            claim,
            evidence_ptr,
            root=root,
            expect_substring=expect_substring,
            expect_sha256=expect_sha256,
            command=command,
        )
        if remote is not None:
            return remote
    local = verify_claim(
        claim,
        evidence_ptr,
        root=root,
        expect_substring=expect_substring,
        expect_sha256=expect_sha256,
    )
    return replace(local, route="fallback")
