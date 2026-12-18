"""Search arms. None of them reads the sealed reference or the held-out rows.

D prunes with the task's SI rules before a tree is fitted. U fits the same
trees in the same order with no SI prune. R keeps a random subset whose
size equals D's admissible count. S repeats D after a derangement of the
input dimension vectors. The oracle fits only the skeleton it was given.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import NamedTuple

from research.dimensional_symbolic.grammar import (
    canonicals_for,
    codes_for,
    expressions_for,
    predict_rows,
    task_admissible,
)
from research.dimensional_symbolic.si_dimensions import Dim
from research.dimensional_symbolic.tasks import VisibleTask

ARM_NAMES: tuple[str, ...] = ("D", "U", "R", "S", "oracle", "shuffled")


class Fitted(NamedTuple):
    """One evaluated tree. A null MSE means the tree was numerically undefined."""

    expr_index: int
    canonical: str
    coefficient: float | None
    train_mse: float | None


class ArmRaw(NamedTuple):
    """Predictions from one arm. Scoring against the reference happens later."""

    arm: str
    fitted: tuple[Fitted, ...]
    n_generated: int
    n_pruned: int
    n_evaluated: int
    cap: int


def fit_scale(
    predicted: Sequence[float] | None,
    observed: Sequence[float],
) -> tuple[float, float] | None:
    """Least-squares scale ``k`` in ``y ≈ k * s``. Null when ``s`` has no energy."""

    if predicted is None or len(predicted) != len(observed) or not observed:
        return None
    ss = 0.0
    sy = 0.0
    for skeleton, target in zip(predicted, observed, strict=True):
        if not math.isfinite(skeleton) or not math.isfinite(target):
            return None
        ss += skeleton * skeleton
        sy += skeleton * target
    if ss <= 1e-18:
        return None
    coefficient = sy / ss
    if not math.isfinite(coefficient):
        return None
    error = 0.0
    for skeleton, target in zip(predicted, observed, strict=True):
        gap = target - coefficient * skeleton
        error += gap * gap
    return coefficient, error / len(observed)


def _fit_index(
    index: int,
    code: tuple[tuple[str, str], ...],
    skeleton: str,
    rows: Sequence[Mapping[str, float]],
    observed: Sequence[float],
) -> Fitted:
    fitted = fit_scale(predict_rows(code, rows), observed)
    if fitted is None:
        return Fitted(index, skeleton, None, None)
    coefficient, mse = fitted
    return Fitted(index, skeleton, coefficient, mse)


def _materials(
    visible: VisibleTask,
) -> tuple[tuple[tuple[tuple[str, str], ...], ...], tuple[str, ...]]:
    codes = codes_for(visible.variables)
    skeletons = canonicals_for(visible.variables)
    return codes, skeletons


@lru_cache(maxsize=128)
def _mask_for_assignment(
    variables: tuple[str, ...],
    dims: tuple[Dim, ...],
    target: Dim,
) -> tuple[bool, ...]:
    env = dict(zip(variables, dims, strict=True))
    expressions = expressions_for(variables)
    return tuple(task_admissible(expr, env, target) for expr in expressions)


def derangement(names: Sequence[str], rng: random.Random) -> tuple[str, ...]:
    """A permutation with no fixed point. A rotation is the fallback."""

    items = list(names)
    for _ in range(64):
        perm = items[:]
        rng.shuffle(perm)
        if all(name != source for name, source in zip(items, perm, strict=True)):
            return tuple(perm)
    return tuple(items[1:] + items[:1])


def _from_mask(
    arm: str,
    visible: VisibleTask,
    mask: Sequence[bool],
    *,
    stop_at_cap: bool,
) -> ArmRaw:
    codes, skeletons = _materials(visible)
    n_generated = len(skeletons)
    chosen: list[Fitted] = []
    evaluated = 0
    for index, keep in enumerate(mask):
        if not keep:
            continue
        if stop_at_cap and evaluated >= visible.cap:
            break
        chosen.append(
            _fit_index(index, codes[index], skeletons[index], visible.train_rows, visible.y_train)
        )
        evaluated += 1
    pruned = sum(1 for keep in mask if not keep)
    return ArmRaw(arm, tuple(chosen), n_generated, pruned, evaluated, visible.cap)


def search_d(visible: VisibleTask) -> ArmRaw:
    """Fit task-admissible trees only, up to the shared cap."""

    return _from_mask("D", visible, visible.admissible, stop_at_cap=True)


def search_u(visible: VisibleTask) -> ArmRaw:
    """Fit the first ``cap`` trees in generation order, admissible or not."""

    codes, skeletons = _materials(visible)
    n_generated = len(skeletons)
    chosen: list[Fitted] = []
    limit = min(visible.cap, n_generated)
    for index in range(limit):
        chosen.append(
            _fit_index(index, codes[index], skeletons[index], visible.train_rows, visible.y_train)
        )
    return ArmRaw("U", tuple(chosen), n_generated, 0, len(chosen), visible.cap)


def search_r(visible: VisibleTask) -> ArmRaw:
    """Keep a random subset of size ``cap`` and fit those trees in order."""

    codes, skeletons = _materials(visible)
    n_generated = len(skeletons)
    rng = random.Random(37_037_500 + visible.seed * 1_000 + visible.task_index)
    keep_count = min(visible.cap, n_generated)
    kept = set(rng.sample(range(n_generated), keep_count)) if keep_count else set()
    chosen: list[Fitted] = []
    for index in range(n_generated):
        if index not in kept:
            continue
        chosen.append(
            _fit_index(index, codes[index], skeletons[index], visible.train_rows, visible.y_train)
        )
    pruned = n_generated - keep_count
    return ArmRaw("R", tuple(chosen), n_generated, pruned, len(chosen), visible.cap)


def search_s(visible: VisibleTask) -> ArmRaw:
    """D's rule after a derangement of the input dimension vectors."""

    rng = random.Random(37_037_600 + visible.seed * 1_000 + visible.task_index)
    sources = derangement(visible.variables, rng)
    env = dict(visible.environment)
    assigned = tuple(env[source] for source in sources)
    mask = _mask_for_assignment(visible.variables, assigned, visible.target)
    raw = _from_mask("S", visible, mask, stop_at_cap=True)
    return raw


def search_oracle(visible: VisibleTask, skeleton: str) -> ArmRaw:
    """Fit the given skeleton once. The search cap is not spent."""

    codes, skeletons = _materials(visible)
    matches = [index for index, name in enumerate(skeletons) if name == skeleton]
    if not matches:
        return ArmRaw("oracle", (), len(skeletons), 0, 0, visible.cap)
    index = matches[0]
    fitted = _fit_index(index, codes[index], skeletons[index], visible.train_rows, visible.y_train)
    return ArmRaw("oracle", (fitted,), len(skeletons), 0, 1, visible.cap)


def search_shuffled(visible: VisibleTask) -> ArmRaw:
    """D's rule on a caller-permuted training target."""

    raw = _from_mask("shuffled", visible, visible.admissible, stop_at_cap=True)
    return raw


def run_arm(name: str, visible: VisibleTask, oracle_skeleton: str | None = None) -> ArmRaw:
    """Dispatch one arm. ``oracle_skeleton`` is read only by the oracle."""

    if name == "D":
        return search_d(visible)
    if name == "U":
        return search_u(visible)
    if name == "R":
        return search_r(visible)
    if name == "S":
        return search_s(visible)
    if name == "shuffled":
        return search_shuffled(visible)
    if name == "oracle":
        if oracle_skeleton is None:
            raise ValueError("oracle requires the skeleton it was given")
        return search_oracle(visible, oracle_skeleton)
    raise ValueError(f"unknown arm {name}")
