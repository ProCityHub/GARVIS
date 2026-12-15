"""Prediction-free local exploration — Adrien D. Thomas / ProCityHub.

Mathematical/model outcomes are candidates, not empirical verification.
This module does not execute external actions or update operational RSI.
"""

from __future__ import annotations

import json
from time import perf_counter_ns, time_ns
from typing import Any, Callable


def explore(
    initial: Any,
    transition: Callable[[Any], Any],
    *,
    steps: int,
    record: Callable[[dict[str, Any]], None],
    describe: Callable[[Any], str] | None = None,
) -> dict[str, Any]:
    """Observe model propagation before optional linguistic interpretation.

    Callbacks must be trusted, local model functions; this is not a sandbox.
    A finite run budget bounds computation, not which outcomes can emerge.
    Evidence is recorded before interpretation; failure retains earlier stages.
    """
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("an explicit finite step budget is required")

    def snapshot(value: Any) -> Any:
        return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))

    started = perf_counter_ns()
    state = snapshot(initial)
    record({"stage": "INITIAL", "state": snapshot(state), "utc_ns": time_ns()})
    completed = 0
    error = None
    for index in range(steps):
        before = perf_counter_ns()
        try:
            candidate = snapshot(transition(snapshot(state)))
        except Exception as exc:
            error = type(exc).__name__
            record({"stage": "INTERRUPTED", "step": index, "error": error,
                    "state": snapshot(state), "utc_ns": time_ns(),
                    "latency_ns": perf_counter_ns() - before})
            break
        record({"stage": "PROPAGATED", "step": index,
                "before": snapshot(state), "after": snapshot(candidate),
                "utc_ns": time_ns(), "latency_ns": perf_counter_ns() - before})
        state = candidate
        completed += 1
    result = {"scope": "LOCAL_MODEL_EXPLORATION", "final_state": snapshot(state),
              "steps_completed": completed, "error": error,
              "total_ns": perf_counter_ns() - started,
              "operational_rsi_updated": False, "prediction_required": False}
    record({"stage": "FINAL", **snapshot(result), "utc_ns": time_ns()})
    if describe is not None:
        result["interpretation"] = describe(snapshot(state))
    return result
