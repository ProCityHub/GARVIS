"""Derived propagation invariants; mathematical architect Adrien D. Thomas.

Deterministic research diagnostics, not empirical validation.
"""
from garvis.article_xix_math import ALPHA, BETA, positive
from garvis.prime_oab_reciprocal import (
    EPOCH_NODES,
    HEARTBEAT_PHASE_COUNT,
    lattice_antipode_ordinal,
    reciprocal_phase_index,
)


def reciprocal_roundtrip(index: int) -> bool:
    """Check restoration under two reciprocal phase operations."""
    return reciprocal_phase_index(reciprocal_phase_index(index)) == index


def epoch_roundtrip(epoch: int) -> bool:
    """Check antipodal restoration and uniqueness across an epoch."""
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("nonnegative integer epoch required")
    start = epoch * EPOCH_NODES
    addresses = range(start, start + EPOCH_NODES)
    mirrors = [lattice_antipode_ordinal(i) for i in addresses]
    return set(mirrors) == set(addresses) and all(
        lattice_antipode_ordinal(j) == i for i, j in zip(addresses, mirrors)
    )


def phase_roundtrip() -> bool:
    return all(reciprocal_roundtrip(i) for i in range(HEARTBEAT_PHASE_COUNT))


def rsi_log_deviation(initial: float, coherence: float, updates: int) -> float:
    """Signed log deviation after constant-C verified updates."""
    from math import log

    initial = positive(initial)
    coherence = positive(coherence)
    if isinstance(updates, bool) or not isinstance(updates, int) or updates < 0:
        raise ValueError("nonnegative integer update count required")
    return BETA**updates * (log(initial) - log(coherence))


def exponent_sum() -> float:
    """Floating-point diagnostic for the exact identity alpha + beta = 1."""
    return ALPHA + BETA
