"""Search arms. Blind searches receive a visible task and a family order.

The oracle search is the only function that takes a family name. It does
not take parameters. Limited search omits inverse-sqrt and is not a
contrast arm. Nothing here reads a sealed reference.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from typing import NamedTuple

from research.cross_domain_transfer.families import (
    EXTENDED_FAMILIES,
    LIBRARY_FAMILIES,
    LIMITED_FAMILIES,
    MEMORY_FAMILIES,
    NEGATIVE_CONTROLS,
    Fit,
    VisibleTask,
    fit_family,
)
from research.cross_domain_transfer.tasks import ACCEPT_TOL


class ArmResult(NamedTuple):
    """A committed search, or an abstention when every fit was singular."""

    abstained: bool
    family: str | None
    params: tuple[float, ...]
    y_hat: tuple[float, ...]
    candidates: int
    accepted: bool
    gate_score: float | None
    stage: str


def _abstain(candidates: int, stage: str) -> ArmResult:
    return ArmResult(
        abstained=True,
        family=None,
        params=(),
        y_hat=(),
        candidates=candidates,
        accepted=False,
        gate_score=None,
        stage=stage,
    )


def _commit(fit: Fit, candidates: int, *, accepted: bool, stage: str) -> ArmResult:
    return ArmResult(
        abstained=False,
        family=fit.family,
        params=fit.params,
        y_hat=fit.test_prediction,
        candidates=candidates,
        accepted=accepted,
        gate_score=fit.gate_error,
        stage=stage,
    )


def iter_fits(order: Sequence[str], task: VisibleTask) -> Iterator[Fit]:
    """Yield candidates in family order, then within-family grid order.

    Every family name is checked before the first fit, so a name outside the
    library fails before any scoring. Later families are fit only if the
    caller keeps asking.
    """

    allowed = set(LIBRARY_FAMILIES) | set(NEGATIVE_CONTROLS)
    for family in order:
        if family not in allowed:
            raise ValueError(f"family is outside the frozen library: {family}")
    for family in order:
        yield from fit_family(family, task)


def search(
    task: VisibleTask,
    order: Sequence[str],
    *,
    early_stop: bool,
    stage: str,
) -> ArmResult:
    """Score candidates in order.

    Early stop commits to the first finite validation error at or below the
    frozen acceptance tolerance. Otherwise the commit is the smallest
    validation error. Ties keep the earlier candidate.
    """

    best: Fit | None = None
    evaluated = 0
    for fit in iter_fits(order, task):
        evaluated += 1
        if not _finite(fit.gate_error):
            continue
        if best is None or fit.gate_error < best.gate_error:
            best = fit
        if early_stop and fit.gate_error <= ACCEPT_TOL:
            return _commit(fit, evaluated, accepted=True, stage=stage)
    if best is None:
        return _abstain(evaluated, stage)
    return _commit(best, evaluated, accepted=False, stage=stage)


def memory_scan(task: VisibleTask, order: Sequence[str]) -> ArmResult:
    """Best memory family, with no early stop. This residual feeds the gate."""

    for family in order:
        if family not in MEMORY_FAMILIES:
            raise ValueError("memory scan received a family outside memory")
    return search(task, order, early_stop=False, stage="memory_best")


def transfer_search(task: VisibleTask, order: Sequence[str]) -> ArmResult:
    """Memory families in the supplied order, stopping at the first acceptance."""

    for family in order:
        if family not in MEMORY_FAMILIES:
            raise ValueError("transfer search received a family outside memory")
    return search(task, order, early_stop=True, stage="transfer")


def exhaustive_search(task: VisibleTask) -> ArmResult:
    """Full library, no early stop. Order is the frozen library order."""

    return search(task, LIBRARY_FAMILIES, early_stop=False, stage="exhaustive")


def limited_search(task: VisibleTask) -> ArmResult:
    """Book-style limited search. Inverse-sqrt is absent. Reported only."""

    if "inverse_sqrt" in LIMITED_FAMILIES:
        raise RuntimeError("limited search must keep inverse-sqrt excluded")
    return search(task, LIMITED_FAMILIES, early_stop=True, stage="limited")


def oracle_search(task: VisibleTask, family: str) -> ArmResult:
    """Fit only the named family. Parameters are not an input."""

    if family not in MEMORY_FAMILIES and family not in NEGATIVE_CONTROLS:
        raise ValueError("oracle family is outside the generating set")
    return search(task, (family,), early_stop=False, stage="oracle")


def gated_transfer(
    task: VisibleTask,
    order: Sequence[str],
    threshold: float,
) -> ArmResult:
    """Best memory family, or exhaustive search when its residual is too large.

    The gate score stays the best memory residual even after a fallback, so
    later code can score the trigger without rewriting it.
    """

    best = memory_scan(task, order)
    if best.abstained or best.gate_score is None:
        return best._replace(stage="transfer")
    if best.gate_score > threshold:
        fallback = exhaustive_search(task)
        return ArmResult(
            abstained=fallback.abstained,
            family=fallback.family,
            params=fallback.params,
            y_hat=fallback.y_hat,
            candidates=best.candidates + fallback.candidates,
            accepted=fallback.accepted,
            gate_score=best.gate_score,
            stage="fallback",
        )
    return best._replace(stage="transfer")


def permute_order(order: Sequence[str], seed: int) -> tuple[str, ...]:
    """Permute a family order with a dedicated generator."""

    items = list(order)
    random.Random(seed).shuffle(items)
    return tuple(items)


def library_without(family: str, order: Sequence[str]) -> tuple[str, ...]:
    """Drop one memory family and keep the relative order of the rest."""

    if family not in MEMORY_FAMILIES:
        raise ValueError("only a memory family can be left out")
    remaining = tuple(name for name in order if name != family)
    if family in remaining:
        raise RuntimeError("left-out family remained in the transfer order")
    if len(remaining) != len(order) - 1:
        raise RuntimeError("leave-one-out did not remove exactly one family")
    return remaining


def exhaustive_still_contains(family: str) -> bool:
    """The full library keeps a left-out memory family, so fallback can find it."""

    return family in LIBRARY_FAMILIES and family not in EXTENDED_FAMILIES


def _finite(value: float) -> bool:
    return math.isfinite(value)
