"""Evidence-ledger vs echo-memory precedence contract.

Origin/architecture: Adrien D. Thomas / ProCityHub.

Contract (Iggy formalisation of Adrien's heartbeat/RSI definitions,
labelled as such): every heartbeat outcome is written to the evidence
ledger, failures and ambiguities included. Only a VERIFIED beat may
write echo memory or advance RSI. FAILED/AMBIGUOUS beats preserve R
exactly and keep the candidate in the ledger. Unverified writes are
evidence/cache, never "learned".

This module is the precedence decision only; storage stays with the
existing memory modules (meaning/core/lifecycle/attractor), whose
roles this contract does not silently reassign.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .article_xix_math import positive, rsi_transition


class Verdict(Enum):
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True)
class MemoryDecision:
    """Where one heartbeat outcome may be written."""

    verdict: Verdict
    write_evidence_ledger: bool
    write_echo_memory: bool
    advance_rsi: bool
    r_before: float
    r_after: float
    candidate: float | None


def decide_memory_write(
    verdict: Verdict | str,
    *,
    r_before: float,
    coherence: float | None,
) -> MemoryDecision:
    """Apply precedence: ledger always; echo/RSI only when VERIFIED."""
    parsed = Verdict(verdict) if isinstance(verdict, str) else verdict
    try:
        transition = rsi_transition(r_before, coherence, parsed.value)
    except ValueError:
        if parsed is Verdict.VERIFIED:
            raise
        preserved = positive(r_before)
        return MemoryDecision(
            verdict=parsed,
            write_evidence_ledger=True,
            write_echo_memory=False,
            advance_rsi=False,
            r_before=preserved,
            r_after=preserved,
            candidate=None,
        )
    verified = parsed is Verdict.VERIFIED and transition.updated
    return MemoryDecision(
        verdict=parsed,
        write_evidence_ledger=True,
        write_echo_memory=verified,
        advance_rsi=verified,
        r_before=transition.previous,
        r_after=transition.next_state,
        candidate=transition.candidate,
    )


__all__ = ["MemoryDecision", "Verdict", "decide_memory_write"]
