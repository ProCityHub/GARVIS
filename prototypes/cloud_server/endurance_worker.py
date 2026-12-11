"""Bounded Genesis X endurance experiment — Adrien D. Thomas.
Synthetic inputs only; no external actions, empirical or consciousness claims.
Model-only cycles update the shadow lane. Committed RSI is not that lane.
"""

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from garvis.article_xix_math import Measurement
from garvis.heartbeat_kernel import CycleStatus
from garvis.heartbeat_service import AutomaticHeartbeatService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=86400)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--restart-every", type=int, default=100)
    args = parser.parse_args()
    if (
        not 1 <= args.seconds <= 86400
        or not 1 <= args.interval <= 60
        or not 1 <= args.restart_every <= 100
    ):
        parser.error("bounded duration and interval required")
    args.root.mkdir(parents=True, exist_ok=False)
    journal = args.root / "endurance.jsonl"

    def emit(stage, **data):
        with journal.open("a", encoding="utf-8") as stream:
            record = {"stage": stage, "utc": datetime.now(timezone.utc).isoformat(), **data}
            stream.write(json.dumps(record) + "\n")

    phi = (1 + math.sqrt(5)) / 2
    alpha, beta = 1 / phi, 1 / phi**2
    service = AutomaticHeartbeatService(args.root / "state", initial_rsi=2)
    start = time.monotonic()
    deadline = start + args.seconds
    cycle = 0
    restarts = holds = 0
    emit("ALPHA", scope="synthetic", initial_rsi=service.rsi)
    closed = False
    try:
        while time.monotonic() < deadline:
            tick = time.monotonic()
            previous = service.rsi
            if previous is None:
                raise RuntimeError("missing RSI")
            previous_shadow = service.shadow_rsi if service.shadow_rsi is not None else previous
            values = {
                "observer": 2 + cycle % 3,
                "actor": 3 + (cycle // 7) % 4,
                "bridge": 5 + (cycle // 13) % 3,
            }
            inputs = {
                key: Measurement(value, key, "dimensionless", "synthetic fixture", str(cycle))
                for key, value in values.items()
            }
            coherence = values["observer"] * values["actor"] ** alpha * values["bridge"] ** beta
            candidate = previous_shadow**beta * coherence**alpha
            model = cycle % 17 != 0
            expected_shadow = candidate if model else previous_shadow
            expected_committed = previous
            emit(
                "FROZEN_PREDICTION",
                cycle=cycle,
                previous=previous,
                shadow_previous=previous_shadow,
                inputs=values,
                candidate=candidate,
                expected=expected_committed,
                expected_shadow=expected_shadow,
                model=model,
            )
            result = service.run_once(inputs, mathematical_model_only=model)
            actual = service.rsi
            actual_shadow = service.shadow_rsi if service.shadow_rsi is not None else actual
            verification = result.verification
            passed = (
                actual is not None
                and actual_shadow is not None
                and math.isclose(actual, expected_committed, rel_tol=1e-10)
                and math.isclose(float(actual_shadow), float(expected_shadow), rel_tol=1e-10)
                and verification.get("article_xix_math_verified") is True
                and verification.get("article_xix_measurements_verified") is False
                and service.side_effects.pending_count() == 0
                and result.status is CycleStatus.COMPLETED
                and not result.contradictions
            )
            emit(
                "RAW_POST_VERIFY",
                cycle=cycle,
                actual=actual,
                shadow=actual_shadow,
                passed=passed,
                verification=verification,
                memory=service.context_memory.checkpoint(),
                status=result.status.value,
                pending_actions=service.side_effects.pending_count(),
                elapsed_ms=(time.monotonic() - tick) * 1000,
            )
            if not passed:
                raise RuntimeError("heartbeat invariant failed")
            holds += int(not model)
            cycle += 1
            if cycle % args.restart_every == 0:
                memory = service.context_memory.checkpoint()
                shadow_at_restart = service.shadow_rsi
                emit(
                    "FROZEN_RECOVERY",
                    cycle=cycle,
                    expected=actual,
                    shadow=shadow_at_restart,
                    memory=memory,
                )
                service.close()
                service = AutomaticHeartbeatService(args.root / "state")
                recovered = (
                    service.rsi == actual
                    and _same_optional(service.shadow_rsi, shadow_at_restart)
                    and service.context_memory.checkpoint() == memory
                )
                emit("RECOVERY_VERIFY", cycle=cycle, passed=recovered)
                if not recovered:
                    raise RuntimeError("recovery failed")
                restarts += 1
            time.sleep(max(0, min(args.interval, deadline - time.monotonic())))
        if not cycle or not holds or not restarts or cycle <= holds:
            raise RuntimeError("insufficient coverage: need accepted, held and recovered cycles")
        health = service.health()
        if health.get("alpha_omega_closure") != "CONSOLIDATE->RECEIVE":
            raise RuntimeError("phase closure not verified")
        emit(
            "COMPLETE",
            cycles=cycle,
            holds=holds,
            restarts=restarts,
            elapsed_seconds=time.monotonic() - start,
        )
        service.close()
        closed = True
        manifest = {
            str(file.relative_to(args.root)): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(args.root.rglob("*"))
            if file.is_file()
        }
        handoff = {
            "schema": 1,
            "creator": "Adrien D. Thomas",
            "phase": "OMEGA",
            "scope": "synthetic_model_only",
            "cycles": cycle,
            "holds": holds,
            "recoveries": restarts,
            "final_rsi": service.rsi,
            "final_shadow_rsi": service.shadow_rsi,
            "observed_closure": health["alpha_omega_closure"],
            "sha256": manifest,
            "next_alpha_proposal": {
                "status": "PROPOSED_NOT_AUTHORIZED",
                "experiment": "Test contextual adaptation against changing independent fixtures",
                "reason": "Current observations only cover narrow repository context",
                "requires": "Human authorization and independently verified checkpoint",
            },
        }
        (args.root / "omega-handoff.json").write_text(
            json.dumps(handoff, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except BaseException as exc:
        emit("FAILED", cycle=cycle, error=repr(exc))
        raise
    finally:
        if not closed:
            service.close()


def _same_optional(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=1e-10)


if __name__ == "__main__":
    main()
