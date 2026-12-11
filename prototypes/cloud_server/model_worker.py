"""ProCityHub cloud prototype — Adrien D. Thomas, creator designation 666.

Synthetic model propagation only. No external actions or empirical claims.
Model-only steps update the shadow lane. Committed RSI stays where it was.
"""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from garvis.article_xix_math import Measurement
from garvis.heartbeat_service import AutomaticHeartbeatService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=12)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()
    if args.cycles < 1 or not math.isfinite(args.interval) or args.interval < 0:
        parser.error("positive cycle count and finite nonnegative interval required")
    args.root.mkdir(parents=True, exist_ok=True)
    journal = args.root / "model-trace.jsonl"

    def emit(stage, **fields):
        record = {"stage": stage, "utc": datetime.now(timezone.utc).isoformat(), **fields}
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, default=str) + "\n")
        print(json.dumps(record, default=str), flush=True)

    def require_rsi(value: float | None, stage: str) -> float:
        if value is None or not math.isfinite(value) or value <= 0:
            emit("INVALID_RSI", location=stage, observed=value, passed=False)
            raise RuntimeError(f"missing or invalid RSI at {stage}")
        return value

    phi = (1 + math.sqrt(5)) / 2
    alpha, beta = 1 / phi, 1 / phi**2
    values = {"observer": 2, "actor": 3, "bridge": 5}
    inputs = {
        key: Measurement(value, key, "dimensionless", "synthetic model", "fixture")
        for key, value in values.items()
    }
    coherence = 2 * 3**alpha * 5**beta
    state_root = args.root / "state"
    service = AutomaticHeartbeatService(state_root, initial_rsi=2)
    try:
        expected_committed = require_rsi(service.rsi, "initial")
        expected_shadow = expected_committed
        for cycle in range(args.cycles):
            start = time.perf_counter()
            before_committed = require_rsi(service.rsi, "before")
            before_shadow = before_committed
            if service.shadow_rsi is not None:
                before_shadow = service.shadow_rsi
            candidate = before_shadow**beta * coherence**alpha
            emit(
                "FROZEN_PREDICTION",
                cycle=cycle,
                previous=before_committed,
                shadow_previous=before_shadow,
                inputs=values,
                coherence=coherence,
                candidate=candidate,
            )
            result = service.run_once(inputs, mathematical_model_only=True)
            observed = require_rsi(service.rsi, "after")
            shadow = require_rsi(service.shadow_rsi, "shadow")
            passed = (
                result.verification.get("article_xix_math_verified") is True
                and result.verification.get("article_xix_measurements_verified") is False
                and math.isclose(observed, before_committed, rel_tol=1e-10)
                and math.isclose(shadow, candidate, rel_tol=1e-10)
            )
            emit(
                "RAW_POST_VERIFY",
                cycle=cycle,
                observed=observed,
                shadow=shadow,
                difference=shadow - candidate,
                verification=result.verification,
                passed=passed,
                elapsed_ms=(time.perf_counter() - start) * 1000,
            )
            if not passed:
                raise RuntimeError("model propagation failed")
            expected_shadow = candidate
            time.sleep(args.interval)
        emit(
            "FROZEN_HOLD_PREDICTION",
            expected=expected_committed,
            shadow=expected_shadow,
        )
        result = service.run_once(inputs, measurements_verified=True)
        held = (
            math.isclose(require_rsi(service.rsi, "hold"), expected_committed, rel_tol=1e-10)
            and math.isclose(
                require_rsi(service.shadow_rsi, "shadow-hold"),
                expected_shadow,
                rel_tol=1e-10,
            )
            and result.verification.get("article_xix_measurements_verified") is False
        )
        emit("UNTRUSTED_FLAG_POST", observed=service.rsi, shadow=service.shadow_rsi, passed=held)
        if not held:
            raise RuntimeError("untrusted flag advanced state")
    finally:
        service.close()
    restored = AutomaticHeartbeatService(state_root)
    try:
        passed = math.isclose(
            require_rsi(restored.rsi, "restart"),
            expected_committed,
            rel_tol=1e-10,
        ) and math.isclose(
            require_rsi(restored.shadow_rsi, "shadow-restart"),
            expected_shadow,
            rel_tol=1e-10,
        )
        emit(
            "RESTART_VERIFY",
            expected=expected_committed,
            shadow=expected_shadow,
            observed=restored.rsi,
            observed_shadow=restored.shadow_rsi,
            passed=passed,
        )
        if not passed:
            raise RuntimeError("restart failed")
    finally:
        restored.close()


if __name__ == "__main__":
    main()
