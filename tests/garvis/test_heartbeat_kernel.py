"""Exact-address tests for HeartbeatKernel episode filing (CAND01).

The heartbeat service owns stages RAW_POST..LEARN (RSI assessment). A
standalone kernel caller may opt into filing all seven stages; LEARN is
then held, never advanced, and protected cycles remain at ACT.
"""

import json
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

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


def _run(
    kernel: HeartbeatKernel,
    *,
    protected: bool = False,
    fail: bool = False,
    diff_fail: bool = False,
    verify_fail: bool = False,
    learn=None,
):
    def execute(_proposal: Mapping[str, Any]) -> dict[str, Any]:
        if fail:
            raise RuntimeError("boom")
        return {"value": 2}

    def diff(pred, post):
        if diff_fail:
            raise RuntimeError("diff boom")
        return {"delta": post["value"] - pred["value"]}

    def verify(_pre, _post, _pred):
        if verify_fail:
            raise RuntimeError("verify boom")
        return {"contradictions": []}

    return kernel.run_cycle(
        observe=lambda: {"observed_at": "t0", "value": 1},
        predict=lambda _pre: {"value": 2},
        propose=lambda _pre, _pred: {"kind": "internal"},
        plan=lambda _pre, _pred, _proposal: {"steps": []},
        is_protected=lambda _proposal: protected,
        execute_internal=execute,
        verify=verify,
        diff=diff,
        learn=learn if learn is not None else lambda _state: None,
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


def test_diff_failure_preserves_raw_post(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)
    state = _run(kernel, diff_fail=True)
    assert state.raw_post == {"value": 2}
    records = filer.replay(state.cycle_id)
    assert [r["stage"] for r in records] == list(STAGES)
    assert records[3]["body"] == {"value": 2}
    assert records[5]["status"] == "FAILED"


def test_verify_failure_preserves_raw_post_and_diff(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)
    state = _run(kernel, verify_fail=True)
    assert state.raw_post == {"value": 2}
    assert state.diff == {"delta": 0}
    records = filer.replay(state.cycle_id)
    assert records[3]["body"] == {"value": 2}
    assert records[4]["body"] == {"delta": 0}
    assert records[5]["status"] == "FAILED"


def test_learn_failure_leaves_episode_at_act(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)
    seen: dict[str, str] = {}

    def learn(state):
        seen["cycle_id"] = state.cycle_id
        raise RuntimeError("learn boom")

    with pytest.raises(RuntimeError, match="learn boom"):
        _run(kernel, learn=learn)
    records = filer.replay(seen["cycle_id"])
    assert [r["stage"] for r in records] == ["RAW_PRE", "PREDICT", "ACT"]


def test_tail_failure_keeps_witness_and_learn(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)
    seen: dict[str, str] = {}

    def boom(*_args, **_kwargs):
        raise OSError("tail boom")

    filer.append_raw_post = boom  # type: ignore[method-assign]
    with pytest.raises(OSError, match="tail boom"):
        _run(kernel, learn=lambda state: seen.update(cycle_id=state.cycle_id))
    records = filer.replay(seen["cycle_id"])
    assert [r["stage"] for r in records] == ["RAW_PRE", "PREDICT", "ACT"]
    db = sqlite3.connect(tmp_path / "witness.sqlite3")
    try:
        row = db.execute("SELECT payload_json FROM results").fetchone()
        assert row is not None
        payload = json.loads(row[0])
        assert payload["raw_post"] == {"value": 2}
        assert payload["raw_post_captured"] is True
        assert payload["diff"] == {"delta": 0}
        assert payload["diff_captured"] is True
    finally:
        db.close()


def test_none_results_preserved_not_placeholders(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)
    state = kernel.run_cycle(
        observe=lambda: {"observed_at": "t0", "value": 1},
        predict=lambda _pre: {"value": 2},
        propose=lambda _pre, _pred: {"kind": "internal"},
        plan=lambda _pre, _pred, _proposal: {"steps": []},
        is_protected=lambda _proposal: False,
        execute_internal=lambda _proposal: None,
        verify=lambda _pre, _post, _pred: {"contradictions": []},
        diff=lambda _pred, _post: None,
        learn=lambda _state: None,
    )
    records = filer.replay(state.cycle_id)
    assert records[3]["body"] is None
    assert records[4]["body"] is None


def test_none_raw_post_preserved_when_diff_fails(tmp_path: Path) -> None:
    kernel, filer = _kernel(tmp_path, complete=True)

    def diff(_pred, _post):
        raise RuntimeError("diff boom")

    state = kernel.run_cycle(
        observe=lambda: {"observed_at": "t0", "value": 1},
        predict=lambda _pre: {"value": 2},
        propose=lambda _pre, _pred: {"kind": "internal"},
        plan=lambda _pre, _pred, _proposal: {"steps": []},
        is_protected=lambda _proposal: False,
        execute_internal=lambda _proposal: None,
        verify=lambda _pre, _post, _pred: {"contradictions": []},
        diff=diff,
        learn=lambda _state: None,
    )
    records = filer.replay(state.cycle_id)
    assert records[3]["body"] is None
    assert records[4]["body"] == {"unavailable": True}
    assert records[5]["status"] == "FAILED"
