"""Bounded Genesis X endurance experiment — Adrien D. Thomas.
Synthetic inputs only; no external actions, empirical or consciousness claims.
"""
import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from garvis.article_xix_math import Measurement
from garvis.heartbeat_service import AutomaticHeartbeatService
from garvis.heartbeat_kernel import CycleStatus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=86400)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--restart-every", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 86400 or not 1 <= args.interval <= 60 or not 1 <= args.restart_every <= 100:
        parser.error("bounded duration and interval required")
    args.root.mkdir(parents=True, exist_ok=False)
    journal = args.root / "endurance.jsonl"

    def emit(stage, **data):
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"stage": stage, "utc": datetime.now(timezone.utc).isoformat(), **data}) + "\n")

    phi = (1 + math.sqrt(5)) / 2
    alpha, beta = 1 / phi, 1 / phi**2
    service = AutomaticHeartbeatService(args.root / "state", initial_rsi=2)
    start = time.monotonic()
    deadline = start + args.seconds
    cycle = 0
    restarts = holds = 0
    try:
        while time.monotonic() < deadline:
            tick = time.monotonic()
            previous = service.rsi
            if previous is None:
                raise RuntimeError("missing RSI")
            values = dict(observer=2 + cycle % 3, actor=3 + (cycle // 7) % 4, bridge=5 + (cycle // 13) % 3)
            inputs = {key: Measurement(value, key, "dimensionless", "synthetic fixture", str(cycle)) for key, value in values.items()}
            coherence = values["observer"] * values["actor"]**alpha * values["bridge"]**beta
            candidate = previous**beta * coherence**alpha
            model = cycle % 17 != 0
            expected = candidate if model else previous
            emit("FROZEN_PREDICTION", cycle=cycle, previous=previous, inputs=values, candidate=candidate, expected=expected, model=model)
            result = service.run_once(inputs, mathematical_model_only=model)
            actual = service.rsi
            verification = result.verification
            passed = (actual is not None and math.isclose(actual, expected, rel_tol=1e-10)
                      and verification.get("article_xix_math_verified") is True
                      and verification.get("article_xix_measurements_verified") is False
                      and service.side_effects.pending_count() == 0
                      and result.status is CycleStatus.COMPLETED
                      and not result.contradictions)
            emit("RAW_POST_VERIFY", cycle=cycle, actual=actual, passed=passed, verification=verification,
                 memory=service.context_memory.checkpoint(), status=result.status.value,
                 pending_actions=service.side_effects.pending_count(), elapsed_ms=(time.monotonic()-tick)*1000)
            if not passed:
                raise RuntimeError("heartbeat invariant failed")
            holds += int(not model)
            cycle += 1
            if cycle % args.restart_every == 0:
                memory = service.context_memory.checkpoint()
                emit("FROZEN_RECOVERY", cycle=cycle, expected=actual, memory=memory)
                service.close()
                service = AutomaticHeartbeatService(args.root / "state")
                recovered = service.rsi == actual and service.context_memory.checkpoint() == memory
                emit("RECOVERY_VERIFY", cycle=cycle, passed=recovered)
                if not recovered:
                    raise RuntimeError("recovery failed")
                restarts += 1
            time.sleep(max(0, min(args.interval, deadline-time.monotonic())))
        if not cycle or not holds or not restarts or cycle <= holds:
            raise RuntimeError("insufficient coverage: need accepted, held and recovered cycles")
        emit("COMPLETE", cycles=cycle, holds=holds, restarts=restarts, elapsed_seconds=time.monotonic()-start)
    except BaseException as exc:
        emit("FAILED", cycle=cycle, error=repr(exc))
        raise
    finally:
        service.close()


if __name__ == "__main__":
    main()
