import json
import signal
import sqlite3
import subprocess
import sys

import pytest

from garvis.timing_evidence import inspect_timing

WORKER = '''
import os,sys,signal
from pathlib import Path
from garvis.heartbeat_kernel import PredictionWitnessLedger,SideEffectQueue,HeartbeatKernel
p=Path(sys.argv[1]); mode=sys.argv[2]
l=PredictionWitnessLedger(p); q=SideEffectQueue(p.with_suffix('.queue')); k=HeartbeatKernel(l,q)
if mode=='prediction':
    original=l.capture
    def kill(*a,**kw):
        original(*a,**kw); os.kill(os.getpid(),signal.SIGKILL)
    l.capture=kill
if mode=='result':
    original=l.append_result
    def kill(*a,**kw):
        original(*a,**kw); os.kill(os.getpid(),signal.SIGKILL)
    l.append_result=kill
if mode=='timing':
    original=l.record_timing
    def kill(*a,**kw):
        original(*a,**kw); os.kill(os.getpid(),signal.SIGKILL)
    l.record_timing=kill
k.run_cycle(
    observe=lambda: {'value':1}, predict=lambda pre: {'value':2},
    propose=lambda pre,pred: {}, plan=lambda *a: {}, is_protected=lambda p:False,
    execute_internal=lambda p:{'value':2}, verify=lambda *a:{'contradictions':[]},
    diff=lambda *a:{}, learn=lambda s:None,
)
l.close(); q.close()
'''


def launch(path, mode):
    return subprocess.run(
        [sys.executable, "-c", WORKER, str(path), mode],
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    "mode,status",
    [
        ("prediction", "PREDICTION_ONLY"),
        ("result", "PARTIAL_RESULT"),
        ("timing", "RECORDED_TOTAL"),
        ("normal", "RECORDED_TOTAL"),
    ],
)
def test_actual_process_interruption(tmp_path, mode, status):
    p = tmp_path / "test.sqlite"
    r = launch(p, mode)
    assert r.returncode == (0 if mode == "normal" else -signal.SIGKILL), r.stderr
    before = p.read_bytes()
    rows = inspect_timing(p)
    assert len(rows) == 1 and rows[0]["status"] == status
    assert inspect_timing(p) == rows and p.read_bytes() == before
    if status != "RECORDED_TOTAL":
        assert rows[0]["total_ns"] is None and rows[0]["callback_status"] is None
    else:
        assert rows[0]["total_ns"] > 0 and rows[0]["callback_status"] == "returned"
    if status == "PARTIAL_RESULT":
        assert rows[0]["measured_ns"]["VERIFY"] >= 0
    if status == "PREDICTION_ONLY":
        assert not rows[0]["measured_ns"]


@pytest.mark.parametrize("mode", ["hash", "negative", "mismatch", "duplicate", "orphan", "total"])
def test_invalid_evidence(tmp_path, mode):
    p = tmp_path / "test.sqlite"
    assert launch(p, "normal").returncode == 0
    with sqlite3.connect(p) as db:
        if mode == "hash":
            db.execute("update frozen_predictions set payload_sha256='wrong'")
        elif mode == "duplicate":
            db.execute(
                "insert into results select 'duplicate',prediction_id,payload_json,recorded_at "
                "from results"
            )
        elif mode == "orphan":
            db.execute("update results set prediction_id='unknown'")
        else:
            table = "results" if mode == "negative" else "cycle_timings"
            value = json.loads(db.execute(f"select payload_json from {table}").fetchone()[0])
            lat = value["latency_ns"]
            if mode == "negative":
                lat["RAW_PRE"] = -1
            elif mode == "mismatch":
                lat["RAW_PRE"] += 1
            else:
                lat["TOTAL"] = 0
            db.execute(f"update {table} set payload_json=?", (json.dumps(value),))
    with pytest.raises(ValueError):
        inspect_timing(p)
