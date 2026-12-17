"""Pinned local Codegen model integration — Adrien D. Thomas / ProCityHub."""

from __future__ import annotations

import hashlib
from pathlib import Path
from time import perf_counter_ns, time_ns
from typing import Any
from uuid import uuid4

from .knowledge_persistence import KnowledgeLedger

SOURCE_REPOSITORY = "ProCityHub/hypercubeheartbeat"
SOURCE_COMMIT = "0e00ea5f3831a9369229008833f822f8f417548c"
SOURCE_BLOB = "5781fc83f9b7bb143d2c80d725820569793ae537"


def run_codegen_model(source: Path, ledger_path: Path, *, steps: int = 1) -> dict[str, Any]:
    """Run only the reviewed local bridge; archive model output without learning.

    This executes a pinned Python model, not a sandbox or external Codegen API.
    Historical model terminology is preserved as data, not accepted truth.
    """
    if type(steps) is not int or not 1 <= steps <= 64:
        raise ValueError("steps must be an integer between 1 and 64")
    data = Path(source).read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if blob != SOURCE_BLOB:
        raise ValueError("Codegen source does not match the reviewed revision")
    namespace: dict[str, Any] = {"__name__": "garvis_pinned_codegen_model"}
    exec(compile(data, str(source), "exec"), namespace)
    bridge = namespace["CodegenAIBridge"]()
    ledger = KnowledgeLedger(ledger_path)
    run_id = uuid4().hex
    origin = {"repository": SOURCE_REPOSITORY, "commit": SOURCE_COMMIT,
              "blob": blob, "sha256": hashlib.sha256(data).hexdigest()}
    started = perf_counter_ns()
    ledger.record({"run_id": run_id, "stage": "INITIAL", "source": origin,
                   "steps": steps, "utc_ns": time_ns(), "scope": "LOCAL_MODEL"})
    results = []
    try:
        for _ in range(steps):
            stage = perf_counter_ns()
            output = bridge.run_cycle()
            ledger.record({"run_id": run_id, "stage": "MODEL_OUTPUT", "source": origin,
                           "output": output, "utc_ns": time_ns(),
                           "latency_ns": perf_counter_ns() - stage, "scope": "LOCAL_MODEL"})
            results.append(output)
    except Exception as exc:
        ledger.record({"run_id": run_id, "stage": "INTERRUPTED", "source": origin,
                       "error": type(exc).__name__, "utc_ns": time_ns()})
        raise
    report = {"run_id": run_id, "source": origin, "scope": "LOCAL_MODEL",
              "outputs": results, "operational_rsi_updated": False,
              "empirical_verification": False, "consciousness": "NOT_ESTABLISHED",
              "external_codegen_service_connected": False,
              "total_ns": perf_counter_ns() - started}
    ledger.record({"stage": "FINAL", "utc_ns": time_ns(), **report})
    return report
