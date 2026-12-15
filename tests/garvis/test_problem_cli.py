import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from garvis.heartbeat_cli import main


def test_list_without_service(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with patch("garvis.heartbeat_cli.AutomaticHeartbeatService") as service:
        assert main(["--root", str(tmp_path), "problem-table"]) == 0
        assert [r["number"] for r in json.loads(capsys.readouterr().out)] == list(range(1, 9))
        service.assert_not_called()
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("code", "number"),
    [("LABEL", 7), ("APPROVAL_REQUIRED", 5), ("MISSING_READING", 2), ("OTHER", 8)],
)
def test_diagnose(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], code: str, number: int
) -> None:
    with patch("garvis.heartbeat_cli.AutomaticHeartbeatService") as service:
        assert (
            main(
                [
                    "--root",
                    str(tmp_path),
                    "diagnose",
                    "--stop",
                    code,
                    "--term",
                    "O",
                    "--role",
                    "observer",
                ]
            )
            == 3
        )
        result = json.loads(capsys.readouterr().out)
        assert result["advisory"]["number"] == number
        assert result["stop_code"] == code
        service.assert_not_called()


@pytest.mark.parametrize(
    ("status", "number"), [("completed", None), ("failed", 8), ("queued_protected_action", 5)]
)
def test_cycle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], status: str, number: int | None
) -> None:
    with patch("garvis.heartbeat_cli.AutomaticHeartbeatService") as service:
        service.return_value.run_once.return_value = SimpleNamespace(
            status=SimpleNamespace(value=status), cycle_id="test", artifact_sha256="fixture"
        )
        assert main(["--root", str(tmp_path), "run-once"]) == (0 if number is None else 3)
        data = json.loads(capsys.readouterr().out)
        if number is None:
            assert "advisory" not in data and data["heartbeat"] == "ACTIVE"
        else:
            assert data["advisory"]["number"] == number and data["heartbeat"] == status.upper()
        service.return_value.close.assert_called_once()
