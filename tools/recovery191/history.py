"""Two sequential synthetic cycles, export interruptions and damaged history."""

import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "src"))
from garvis.heartbeat_service import AutomaticHeartbeatService as S, Measurement

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    journal = root / "rsi_empirical_applied.jsonl"
    expected = 2
    phi = (1 + math.sqrt(5)) / 2
    for x in [3, 4]:
        expected = expected ** (1 / phi**2) * (2 * x) ** (1 / phi)
        print("PREDICT", expected, flush=True)
        s = S(root, initial_rsi=2)
        a = {"observer": 2, "actor": x, "bridge": x}
        original = s._append_jsonl

        def fail(path, row, original=original):
            if path == journal:
                raise OSError("synthetic failed export")
            original(path, row)

        s._append_jsonl = fail
        try:
            s.run_once(
                {
                    k: Measurement(v, k, "dimensionless", "synthetic", "fixture")
                    for k, v in a.items()
                },
                post_raw=a,
            )
        except OSError:
            pass
        else:
            raise RuntimeError("missing failure")
        try:
            s.run_once()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("new work admitted")
        s.close()
        s = S(root)
        print("OBSERVED", s.rsi)
        if not math.isclose(s.rsi, expected):
            raise RuntimeError("lost transition")
        s.close()
    lines = journal.read_bytes().splitlines(True)
    if len(lines) != 2:
        raise RuntimeError("wrong count")
    changed = json.loads(lines[0])
    changed["next_state"] += 1
    altered = json.dumps(changed).encode() + b"\n" + lines[1]
    for bad in (lines[1], lines[0] + lines[1][:8], lines[0] * 2, altered):
        journal.write_bytes(bad)
        try:
            S(root)
        except ValueError:
            pass
        else:
            raise RuntimeError("damaged history accepted")
        if journal.read_bytes() != bad:
            raise RuntimeError("damage overwritten")
    print("history validation PASS")
