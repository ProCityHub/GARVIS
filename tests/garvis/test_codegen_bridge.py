from pathlib import Path

import pytest

from garvis.brain_binding import HeartbeatBrainBinding
from garvis.heartbeat_cli import main


def test_unreviewed_source_never_executes(tmp_path):
    source = tmp_path / "bridge.py"
    marker = tmp_path / "executed"
    source.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()")
    with pytest.raises(ValueError, match="reviewed revision"):
        HeartbeatBrainBinding().run_codegen_model(source, tmp_path / "ledger.sqlite")
    assert not marker.exists()
    assert not (tmp_path / "ledger.sqlite").exists()


@pytest.mark.parametrize("steps", [0, -1, True, 65])
def test_invalid_steps_leave_no_evidence(tmp_path, steps):
    with pytest.raises(ValueError, match="steps"):
        HeartbeatBrainBinding().run_codegen_model(Path("absent"), tmp_path / "ledger", steps=steps)
    assert not (tmp_path / "ledger").exists()


def test_cli_missing_source_reports_failure(tmp_path, capsys):
    assert (
        main(["--root", str(tmp_path), "codegen-model", "--source", str(tmp_path / "absent")]) == 3
    )
    assert "FAILED" in capsys.readouterr().out
