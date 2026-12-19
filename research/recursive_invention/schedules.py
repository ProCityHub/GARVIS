"""Matched-cap budget schedules. Allocations are integers and sum to B_max."""

from __future__ import annotations

from collections.abc import Sequence

B_MAX = 1500
N_ROUNDS = 10
SCHEDULE_NAMES: tuple[str, ...] = ("Fixed", "Linear", "Fib", "Exp", "Adaptive")


def largest_remainder(weights: Sequence[int], total: int) -> tuple[int, ...]:
    """Scale positive weights to ``total`` with the largest-remainder method."""

    if total < 0:
        raise ValueError("total must be non-negative")
    if not weights:
        raise ValueError("weights must be non-empty")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must be non-negative")
    count = len(weights)
    if total == 0:
        return tuple(0 for _ in weights)
    mass = sum(weights)
    if mass == 0:
        base = total // count
        rem = total - base * count
        values = [base for _ in weights]
        for index in range(rem):
            values[index] += 1
        return tuple(values)
    raw = [total * weight / mass for weight in weights]
    floors = [int(value) for value in raw]
    remainder = total - sum(floors)
    order = sorted(
        range(count),
        key=lambda index: (raw[index] - floors[index], weights[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        floors[index] += 1
    if sum(floors) != total:
        raise RuntimeError("largest-remainder allocation lost a unit")
    return tuple(floors)


def _weights(name: str) -> tuple[int, ...]:
    if name == "Fixed":
        return tuple(1 for _ in range(N_ROUNDS))
    if name == "Linear":
        return tuple(range(1, N_ROUNDS + 1))
    if name == "Fib":
        values = [1, 1]
        while len(values) < N_ROUNDS:
            values.append(values[-1] + values[-2])
        return tuple(values)
    if name == "Exp":
        return tuple(2**index for index in range(N_ROUNDS))
    raise ValueError(f"unknown static schedule {name}")


def static_schedule(name: str, total: int = B_MAX) -> tuple[int, ...]:
    chunks = largest_remainder(_weights(name), total)
    if sum(chunks) != total:
        raise RuntimeError(f"{name} allocation does not sum to {total}")
    if any(chunk < 1 for chunk in chunks):
        raise RuntimeError(f"{name} produced an empty round")
    return chunks


def split_pools(chunk: int, macro_weight: float, base_weight: float) -> tuple[int, int]:
    """Split one round between the macro pool and the base pool."""

    if chunk < 0:
        raise ValueError("chunk must be non-negative")
    if chunk == 0:
        return 0, 0
    left = max(macro_weight, 0.0)
    right = max(base_weight, 0.0)
    if left == 0.0 and right == 0.0:
        left = 1.0
        right = 1.0
    weights = (max(int(round(left * 1000)), 0), max(int(round(right * 1000)), 0))
    scaled = largest_remainder(weights, chunk)
    return scaled[0], scaled[1]


def adaptive_next_chunk(
    remaining_budget: int,
    remaining_rounds: int,
    contradiction_rate: float,
) -> int:
    """Choose the next Adaptive chunk and leave at least one unit per later round."""

    if remaining_rounds <= 0:
        raise ValueError("remaining_rounds must be positive")
    if remaining_budget < remaining_rounds:
        raise ValueError("remaining budget cannot fill the remaining rounds")
    if remaining_rounds == 1:
        return remaining_budget
    rate = min(max(contradiction_rate, 0.0), 1.0)
    raw = (remaining_budget / remaining_rounds) * (0.5 + rate)
    chunk = int(round(raw))
    ceiling = remaining_budget - (remaining_rounds - 1)
    if chunk < 1:
        chunk = 1
    if chunk > ceiling:
        chunk = ceiling
    return chunk


def laplace_rate(events: int, trials: int) -> float:
    if events < 0 or trials < 0 or events > trials:
        raise ValueError("Laplace counts are inconsistent")
    return (events + 1) / (trials + 2)
