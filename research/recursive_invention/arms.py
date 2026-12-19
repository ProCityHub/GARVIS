"""Search arms. None of them reads the sealed reference or the held-out rows."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import NamedTuple

from research.dimensional_symbolic.grammar import (
    BINARY,
    CONSTANTS,
    UNARY,
    Expr,
    binary,
    compile_expr,
    const,
    dimension_of,
    predict_rows,
    unary,
    var,
)
from research.dimensional_symbolic.si_dimensions import Dim
from research.recursive_invention.library import (
    Macro,
    expanded_canonical,
    inject_macros,
    rewrite_exp,
)
from research.recursive_invention.schedules import (
    N_ROUNDS,
    adaptive_next_chunk,
    laplace_rate,
    largest_remainder,
    split_pools,
    static_schedule,
)
from research.recursive_invention.tasks import (
    CONTRADICTION_NRMSE,
    MAX_NODES,
    TIE_MSE,
    VERIFY_NRMSE,
    VisibleTask,
)

ARM_NAMES: tuple[str, ...] = ("F", "R", "S", "O", "N")


class Fitted(NamedTuple):
    """One evaluated tree. A null MSE means the tree was numerically undefined."""

    canonical: str
    coefficient: float | None
    train_mse: float | None
    train_nrmse: float | None
    uses_macro: bool
    expr: Expr


class ArmRaw(NamedTuple):
    """Predictions from one arm. Scoring against the reference happens later."""

    arm: str
    fitted: tuple[Fitted, ...]
    n_evaluated: int
    cap: int
    schedule: tuple[int, ...]
    verified_fit: bool
    selected: Fitted | None


class Candidate(NamedTuple):
    expr: Expr
    canonical: str
    uses_macro: bool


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


def train_nrmse(mse: float, observed: Sequence[float]) -> float | None:
    if not observed:
        return None
    energy = sum(value * value for value in observed) / len(observed)
    if energy <= 1e-18:
        return None
    return math.sqrt(mse) / math.sqrt(energy)


def _macro_count(expr: Expr, names: frozenset[str]) -> int:
    count = 1 if expr.op == "var" and expr.leaf in names else 0
    if expr.a is not None:
        count += _macro_count(expr.a, names)
    if expr.b is not None:
        count += _macro_count(expr.b, names)
    return count


def _leaves(variables: Sequence[str], macro_ids: Sequence[str]) -> list[Expr]:
    leaves = [var(name) for name in variables]
    leaves.extend(var(name) for name in macro_ids)
    leaves.extend(const(name) for name in CONSTANTS)
    return leaves


def _size_bucket(
    pools: list[dict[Dim, list[Expr]]],
    size: int,
    env: dict[str, Dim],
    target: Dim,
    names: frozenset[str],
) -> list[Expr]:
    if size > 1:
        for op in UNARY:
            for children in pools[size - 1].values():
                for child in children:
                    expr = unary(op, child)
                    root = dimension_of(expr, env)
                    if root is not None:
                        pools[size][root].append(expr)
        for op in BINARY:
            for left_size in range(1, size - 1):
                right_size = size - 1 - left_size
                if right_size < 1:
                    continue
                for left_dim, lefts in pools[left_size].items():
                    for right_dim, rights in pools[right_size].items():
                        if op in {"add", "sub"} and left_dim != right_dim:
                            continue
                        for left in lefts:
                            for right in rights:
                                expr = binary(op, left, right)
                                root = dimension_of(expr, env)
                                if root is not None:
                                    pools[size][root].append(expr)
    bucket = list(pools[size].get(target, ()))
    bucket.sort(key=lambda expr: -_macro_count(expr, names))
    return bucket


@lru_cache(maxsize=64)
def prepare_candidates_cached(
    variables: tuple[str, ...],
    dims: tuple[Dim, ...],
    target: Dim,
    macro_ids: tuple[str, ...],
    macro_dims: tuple[Dim, ...],
    macro_keys: tuple[str, ...],
    cap: int,
) -> tuple[Candidate, ...]:
    """Unique expanded canonicals, stopping once the shared cap is filled."""

    env = dict(zip(variables, dims, strict=True))
    for macro_id, dim in zip(macro_ids, macro_dims, strict=True):
        env[macro_id] = dim
    pools: list[dict[Dim, list[Expr]]] = [defaultdict(list) for _ in range(MAX_NODES + 1)]
    for leaf in _leaves(variables, macro_ids):
        leaf_dim = dimension_of(leaf, env)
        if leaf_dim is not None:
            pools[1][leaf_dim].append(leaf)
    names = frozenset(macro_ids)
    defining = dict(zip(macro_ids, (_expr_from_key(key) for key in macro_keys), strict=True))
    unique: list[Candidate] = []
    seen: set[str] = set()
    for size in range(1, MAX_NODES + 1):
        for expr in _size_bucket(pools, size, env, target, names):
            canon = expanded_canonical(expr, defining)
            if canon in seen:
                continue
            seen.add(canon)
            unique.append(Candidate(expr, canon, _macro_count(expr, names) > 0))
            if len(unique) >= cap:
                return tuple(unique)
    return tuple(unique)


def _expr_key(expr: Expr) -> str:
    if expr.op in {"var", "const"}:
        return f"{expr.op}:{expr.leaf}"
    left = _expr_key(expr.a) if expr.a is not None else ""
    right = _expr_key(expr.b) if expr.b is not None else ""
    return f"{expr.op}({left},{right})"


def _expr_from_key(key: str) -> Expr:
    if key.startswith("var:"):
        return var(key[4:])
    if key.startswith("const:"):
        return const(key[6:])
    op, _, rest = key.partition("(")
    body = rest[:-1]
    if op in UNARY:
        return unary(op, _expr_from_key(body[:-1] if body.endswith(",") else body))
    depth = 0
    split = None
    for index, char in enumerate(body):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            split = index
            break
    if split is None:
        raise ValueError(f"cannot parse {key}")
    return binary(op, _expr_from_key(body[:split]), _expr_from_key(body[split + 1 :]))


def prepare_candidates(
    visible: VisibleTask,
    macros: Sequence[Macro],
) -> tuple[Candidate, ...]:
    return prepare_candidates_cached(
        visible.variables,
        tuple(dim for _, dim in visible.environment),
        visible.target,
        tuple(macro.macro_id for macro in macros),
        tuple(macro.dimension for macro in macros),
        tuple(_expr_key(macro.expr) for macro in macros),
        visible.cap,
    )


def _fit_candidate(
    candidate: Candidate,
    rows: Sequence[Mapping[str, float]],
    observed: Sequence[float],
) -> Fitted:
    predicted = predict_rows(compile_expr(candidate.expr), rows)
    fitted = fit_scale(predicted, observed)
    if fitted is None:
        return Fitted(candidate.canonical, None, None, None, candidate.uses_macro, candidate.expr)
    coefficient, mse = fitted
    return Fitted(
        candidate.canonical,
        coefficient,
        mse,
        train_nrmse(mse, observed),
        candidate.uses_macro,
        candidate.expr,
    )


def select_fitted(fitted: Sequence[Fitted]) -> Fitted | None:
    best: Fitted | None = None
    for item in fitted:
        if item.train_mse is None:
            continue
        if best is None or best.train_mse is None or item.train_mse < best.train_mse:
            best = item
    return best


def verified_fit(fitted: Sequence[Fitted]) -> bool:
    selected = select_fitted(fitted)
    if selected is None or selected.train_mse is None or selected.train_nrmse is None:
        return False
    if selected.train_nrmse > VERIFY_NRMSE:
        return False
    rival: float | None = None
    for item in fitted:
        if item.train_mse is None or item.canonical == selected.canonical:
            continue
        if rival is None or item.train_mse < rival:
            rival = item.train_mse
    if rival is not None and rival - selected.train_mse <= TIE_MSE:
        return False
    return True


def _complete_schedule(name: str, cap: int, allocations: Sequence[int]) -> tuple[int, ...]:
    if name != "Adaptive":
        full = static_schedule(name, cap)
        if sum(full) != cap:
            raise RuntimeError("static schedule lost the cap")
        return full
    values = list(allocations)
    remaining = cap - sum(values)
    leftover = N_ROUNDS - len(values)
    if leftover < 0:
        raise RuntimeError("adaptive schedule overran the round count")
    if leftover == 0:
        if remaining != 0:
            values[-1] += remaining
        return tuple(values)
    if remaining < leftover:
        raise RuntimeError("adaptive remainder cannot fill later rounds")
    values.extend(largest_remainder(tuple(1 for _ in range(leftover)), remaining))
    if len(values) != N_ROUNDS or sum(values) != cap:
        raise RuntimeError("adaptive schedule lost the cap")
    return tuple(values)


def search(
    arm: str,
    visible: VisibleTask,
    macros: Sequence[Macro],
    schedule_name: str,
) -> ArmRaw:
    """Evaluate admissible trees under one named schedule and the shared cap."""

    rows: Sequence[Mapping[str, float]] | None
    if macros:
        rows = inject_macros(visible.train_rows, macros)
    else:
        rows = visible.train_rows
    planned = (
        static_schedule("Fixed", visible.cap)
        if schedule_name == "Adaptive"
        else static_schedule(schedule_name, visible.cap)
    )
    if rows is None:
        return ArmRaw(arm, (), 0, visible.cap, planned, False, None)
    candidates = prepare_candidates(visible, macros)
    macro_queue = [item for item in candidates if item.uses_macro]
    base_queue = [item for item in candidates if not item.uses_macro]
    merged = list(candidates)
    fitted: list[Fitted] = []
    evaluated = 0
    allocations: list[int] = []
    remaining_budget = visible.cap
    contradiction_rate = 0.5
    macro_fits = 0
    macro_evals = 0
    base_fits = 0
    base_evals = 0
    merge_cursor = 0
    macro_cursor = 0
    base_cursor = 0
    for round_index in range(N_ROUNDS):
        remaining_rounds = N_ROUNDS - round_index
        if schedule_name == "Adaptive":
            if round_index == 0:
                chunk = static_schedule("Fixed", visible.cap)[0]
            else:
                chunk = adaptive_next_chunk(remaining_budget, remaining_rounds, contradiction_rate)
            macro_share, base_share = split_pools(
                chunk,
                (macro_fits + 1) / (macro_evals + 2),
                (base_fits + 1) / (base_evals + 2),
            )
            if not macro_queue:
                base_share += macro_share
                macro_share = 0
            if not base_queue:
                macro_share += base_share
                base_share = 0
        else:
            chunk = static_schedule(schedule_name, visible.cap)[round_index]
            macro_share, base_share = chunk, 0
        allocations.append(chunk)
        remaining_budget -= chunk
        round_contradictions = 0
        round_evals = 0
        spent_macro = 0
        spent_base = 0
        spent = 0
        while spent < chunk and evaluated < visible.cap:
            candidate: Candidate | None = None
            if schedule_name == "Adaptive":
                take_macro = spent_macro < macro_share and macro_cursor < len(macro_queue)
                take_base = spent_base < base_share and base_cursor < len(base_queue)
                if take_macro:
                    candidate = macro_queue[macro_cursor]
                    macro_cursor += 1
                    spent_macro += 1
                elif take_base:
                    candidate = base_queue[base_cursor]
                    base_cursor += 1
                    spent_base += 1
                elif macro_cursor < len(macro_queue):
                    candidate = macro_queue[macro_cursor]
                    macro_cursor += 1
                    spent_macro += 1
                elif base_cursor < len(base_queue):
                    candidate = base_queue[base_cursor]
                    base_cursor += 1
                    spent_base += 1
                else:
                    break
            else:
                if merge_cursor >= len(merged):
                    break
                candidate = merged[merge_cursor]
                merge_cursor += 1
            item = _fit_candidate(candidate, rows, visible.y_train)
            fitted.append(item)
            evaluated += 1
            spent += 1
            round_evals += 1
            if item.uses_macro:
                macro_evals += 1
            else:
                base_evals += 1
            contradicted = item.train_nrmse is None or item.train_nrmse > CONTRADICTION_NRMSE
            if contradicted:
                round_contradictions += 1
            elif item.uses_macro:
                macro_fits += 1
            else:
                base_fits += 1
            if verified_fit(fitted):
                schedule = _complete_schedule(schedule_name, visible.cap, allocations)
                return ArmRaw(
                    arm,
                    tuple(fitted),
                    evaluated,
                    visible.cap,
                    schedule,
                    True,
                    select_fitted(fitted),
                )
        if round_evals:
            contradiction_rate = laplace_rate(round_contradictions, round_evals)
        if evaluated >= visible.cap:
            break
        if schedule_name != "Adaptive" and merge_cursor >= len(merged):
            break
        if (
            schedule_name == "Adaptive"
            and macro_cursor >= len(macro_queue)
            and base_cursor >= len(base_queue)
        ):
            break
    schedule = _complete_schedule(schedule_name, visible.cap, allocations)
    return ArmRaw(
        arm,
        tuple(fitted),
        evaluated,
        visible.cap,
        schedule,
        verified_fit(fitted),
        select_fitted(fitted),
    )


def search_oracle(visible: VisibleTask, skeleton: Expr, canonical_name: str) -> ArmRaw:
    """Fit the given skeleton once. The search cap is not spent."""

    rewritten = rewrite_exp(skeleton)
    candidate = Candidate(rewritten, canonical_name, False)
    item = _fit_candidate(candidate, visible.train_rows, visible.y_train)
    schedule = static_schedule("Fixed", visible.cap)
    return ArmRaw("O", (item,), 1, visible.cap, schedule, verified_fit((item,)), item)


def run_arm(
    name: str,
    visible: VisibleTask,
    macros: Sequence[Macro] = (),
    schedule_name: str = "Fixed",
    oracle_expr: Expr | None = None,
    oracle_canonical: str | None = None,
) -> ArmRaw:
    if name == "O":
        if oracle_expr is None or oracle_canonical is None:
            raise ValueError("oracle requires the skeleton it was given")
        return search_oracle(visible, oracle_expr, oracle_canonical)
    if name in {"F", "N"}:
        return search(name, visible, (), schedule_name)
    if name in {"R", "S"}:
        return search(name, visible, macros, schedule_name)
    raise ValueError(f"unknown arm {name}")
