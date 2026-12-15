"""GARVIS Termux regression: local CLI import must not require remote SDKs.

Attributed to Adrien D. Thomas / ProCityHub. This suite is independent of
the Qwen model file and does not perform an external action or network call.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _offline_python(*args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment.pop("PYTHONHOME", None)
    environment.pop("OPENAI_API_KEY", None)
    environment.pop("ANTHROPIC_API_KEY", None)
    return subprocess.run(
        [sys.executable, "-S", *args],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )


def test_offline_local_cli_import_does_not_load_remote_sdk() -> None:
    code = """
import sys
import garvis
import garvis.cli as cli
assert 'garvis.assistant' not in sys.modules
assert 'garvis.resilient_runtime' not in sys.modules
assert 'garvis.lattice_cycle_cli' not in sys.modules
assert 'agents' not in sys.modules
assert 'openai' not in sys.modules
assert cli.build_parser().parse_args(['hello']).remote is False
print('LOCAL_IMPORT_OK')
"""
    result = _offline_python("-c", code)
    assert result.returncode == 0, result.stderr
    assert "LOCAL_IMPORT_OK" in result.stdout


def test_offline_local_cli_help_works_without_site_packages() -> None:
    result = _offline_python("-m", "garvis.cli", "--help")
    assert result.returncode == 0, result.stderr
    assert "garvis" in result.stdout
    assert "--remote" in result.stdout
    assert "--no-memory" in result.stdout


def test_existing_garvis_public_remote_exports_are_preserved() -> None:
    # Normal CI environment has optional remote dependencies installed.
    from garvis import GarvisAssistant, RequestAssessment
    from garvis.assistant import (
        GarvisAssistant as ExpectedGarvisAssistant,
        RequestAssessment as ExpectedRequestAssessment,
    )
    assert GarvisAssistant is ExpectedGarvisAssistant
    assert RequestAssessment is ExpectedRequestAssessment


def test_existing_core_exports_remain_available_offline() -> None:
    result = _offline_python(
        "-c",
        "from garvis import DigitalLaw; assert DigitalLaw().get_law('identity')",
    )
    assert result.returncode == 0, result.stderr
