"""Synthetic only. Adrien D. Thomas / Genesis X. Single writer per sandbox."""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "src"))
from garvis.heartbeat_service import AutomaticHeartbeatService as S, Measurement
from garvis.metabolic_reserve import ReservedHeartbeat

axes = {"observer": 2, "actor": 3, "bridge": 3}


def run(s, **kw):
    return s.run_once(
        {k: Measurement(v, k, "dimensionless", "synthetic", "fixture") for k, v in axes.items()},
        post_raw=axes,
        **kw,
    )


if len(sys.argv) > 2:
    root = Path(sys.argv[2])
    point = sys.argv[3]
    s = S(root, initial_rsi=2)
    original = s._append_jsonl

    def append(path, row):
        if path.name == "rsi_empirical_applied.jsonl":
            if point == "before_export":
                os._exit(73)
            original(path, row)
            os._exit(73)
        original(path, row)

    if point == "before_commit":
        original_write = s._write_state

        def write(payload):
            if payload.get("article_xix_rsi") not in (None, 2):
                os._exit(73)
            original_write(payload)

        s._write_state = write
    else:
        s._append_jsonl = append
    run(s)
    raise RuntimeError("fault missed")
phi = (1 + math.sqrt(5)) / 2
expected = 2 ** (1 / phi**2) * 6 ** (1 / phi)
for point in ["after_export", "before_export", "before_commit"]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        print("PREDICT", point, expected, "one receipt", flush=True)
        proc = subprocess.run(
            [sys.executable] + ["-O"] * sys.flags.optimize + [__file__, sys.argv[1], tmp, point]
        )
        if proc.returncode != 73:
            raise RuntimeError(proc.returncode)
        for i in range(3):
            s = S(root, initial_rsi=2)
            rows = (root / "rsi_empirical_applied.jsonl").read_text().splitlines()
            print("OBSERVED", point, i, s.rsi, len(rows))
            if not math.isclose(s.rsi, expected) or len(rows) != 1:
                raise RuntimeError("RSI drift")
            if s.submit_episode_report(json.loads(rows[0])["cycle_id"])["accepted"]:
                raise RuntimeError("duplicate")
            s.close()


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    s = S(root, initial_rsi=2)
    b = ReservedHeartbeat(s, 1000, 200)
    for cost, auth in [(1, False), (801, True), (True, True), (-1, True), (10, 1)]:
        try:
            b.run_once(cost, authorized=auth)
        except (PermissionError, ValueError):
            pass
        else:
            raise RuntimeError("invalid admission")
    if b.remaining != 1000:
        raise RuntimeError("denial charged")
    b.run_once(800, authorized=True)
    seq = s.sequence
    try:
        b.run_once(1, authorized=True)
    except ValueError:
        pass
    else:
        raise RuntimeError("reserve spent")
    b.recover(200, authorized=True)
    if b.remaining or s.sequence != seq or s.rsi != 2:
        raise RuntimeError("reserve or hold")
    s.close()
    print("Reserve gate and ambiguous hold PASS")
