"""Exact-address tests for HeartbeatKernel episode filing (CAND01).

The heartbeat service owns stages RAW_POST..LEARN (RSI assessment). A
standalone kernel caller may opt into filing all seven stages; LEARN is
then held, never advanced, and protected cycles remain at ACT.
"""

from pathlib import Path
from typing import Any, Mapping

from garvis.episodes import STAGES, EpisodeFiler
from garvis.heartbeat_kernel import (
    HeartbeatKernel,
    PredictionWitnessLedger,
    SideEffectQueue,
)


def _kernel(tmp_path: Path, *, complete: bool) -> tuple[HeartbeatKernel, EpisodeFiler]:
    filer = EpisodeFiler(tmp_path / "episodes")
    kernel = HeartbeatKernel(
        PredictionWitnessLedger(tmp_path / "witness.sqlite3"),
        SideEffectQueue(tmp_path / "effects.sqlite3"),
        episode_filer=filer,
        file_remaining_stages=complete,
    )
    return kernel, filer


def _run(kernel: HeartbeatKernel, *, protected: bool = False, fail: bool = False):
    def execute(_proposal: Mapping[str, Any]) -> dict[str, Any]:
        if fail:
            raise RuntimeError("boom")
        return {"value": 2}

    return kernel.run_cycle(
        observe=lambda: {"observed_at": "t0", "value": 1},
        predict=lambda _pre: {"value": 2},
        propose=lambda _pre, _pred: {"kind": "internal"},
        plan=lambda _pre, _pred, _proposal: {"steps": []},
        is_protected=lambda _proposal: protected,
        execute_internal=execute,
        verify=lambda _pre, _post, _pred: {"contradictions": []},
        diff=lambda pred, post: {"delta": post["value"] - pred["value"]},
        learn=lambda _state: None,
    )


def test_standalone_kernel_files_all_seven_stages_held(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)
    state = _run(kernel)
    records = filer.replay(state.cycle_id)
    assert [r["stage"] for r in records] == list(STAGES)
    verify = records[5]
    assert verify["status"] == "AMBIGUOUS"  # kernel claims no RSI advance
    learn = records[6]
    assert learn["status"] == "held"
    body = learn["body"]
    assert isinstance(body, dict)
    transition = body["state_transition"]
    assert isinstance(transition, dict)
    assert transition["updated"] is False
    assert transition["previous"] is None


def test_failed_cycle_files_seven_stages_failed_held(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)
    state = _run(kernel, fail=True)
    records = filer.replay(state.cycle_id)
    assert [r["stage"] for r in records] == list(STAGES)
    assert records[5]["status"] == "FAILED"
    assert records[6]["status"] == "held"


def test_protected_cycle_remains_at_act(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)
    state = _run(kernel, protected=True)
    records = filer.replay(state.cycle_id)
    assert [r["stage"] for r in records] == ["RAW_PRE", "PREDICT", "ACT"]


def test_default_kernel_leaves_remaining_stages_to_service(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=False)
    state = _run(kernel)
    records = filer.replay(state.cycle_id)
    assert [r["stage"] for r in records] == ["RAW_PRE", "PREDICT", "ACT"]
