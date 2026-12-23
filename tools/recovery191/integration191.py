"""Disposable synthetic startup and fault injection. No production database copied."""

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch


def check(ok):
    if not ok:
        raise RuntimeError("Integration check failed")


def main():
    root = Path(sys.argv[1]).resolve()
    old = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        here = Path(tmp)
        for p in [*root.glob("*.py"), *root.glob("PCH-*.json")]:
            shutil.copyfile(p, here / p.name)
        for p in (root / "src").rglob("*.py"):
            dest = here / p.relative_to(root)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p, dest)
        os.chdir(tmp)
        try:
            run(here)
        finally:
            os.chdir(old)


def run(here):
    sys.path[:0] = [str(here), str(here / "src")]
    from garvis.memory_lifecycle import MemoryStore
    from garvis_unified_math_137 import UnifiedMathematicalGARVIS as U
    from genesis_reasoning_108 import FoundationalReasoning

    workspace = here / "cognitive_runtime_121"
    cmd = [sys.executable] + ["-O"] * sys.flags.optimize + ["genesis_cognitive_runtime_121.py"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    check(result.returncode and not workspace.exists() and list(here.glob(".bootstrap-121-*")))
    print("Missing evidence preserved without publishing partial workspace")
    FoundationalReasoning().research.ingest(
        b"ARTICLE X - Genesis X mind principle\nconsciousness mind principle\n",
        "synthetic test",
        "test",
    )
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    b = U()
    check(b.runtime.inspect()["counts"] == {"predictions": 4, "results": 4, "accepted": 3})
    saved = MemoryStore.remember_episode
    marker = workspace / "native_heartbeat/episode-receipt.pending"

    def fault(self, filer, cycle_id):
        if marker.exists():
            raise sqlite3.OperationalError("synthetic locked database")
        return saved(self, filer, cycle_id)

    with patch.object(MemoryStore, "remember_episode", fault):
        out = b.respond("what is the period of 440 Hz?")
        check(
            out["status"] == "VERIFIED" and out["answer"]["period_s"] == "1/440" and marker.exists()
        )
    out = U().respond("now 880 hz")
    check(out["answer"]["period_s"] == "1/880" and not marker.exists())
    check(U().respond("now 1/0 hz")["status"] == "CLARIFY")
    print("4/4/3 startup, deferred receipt retry, period context and invalid denominator passed")
    subprocess.run(cmd[:-1] + ["genesis_mathematical_runtime_136.py"], check=True)
    subprocess.run(cmd[:-1] + ["garvis_unified_math_137.py", "--test"], check=True)
    with closing(sqlite3.connect(workspace / "cognition.sqlite3")) as db:
        db.execute("delete from results where rowid=4")
        db.commit()
    try:
        U()
    except RuntimeError as exc:
        print("Damaged bootstrap rejected", exc)
    else:
        raise RuntimeError("Partial bootstrap accepted")


if __name__ == "__main__":
    main()
