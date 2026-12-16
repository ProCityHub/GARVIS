"""Run a configured lattice CLI and return its JSON, or say it is unavailable.

Commands come from an explicit argument or from the environment. A missing
command, a timeout, a non-JSON reply, or a schema failure is ``unavailable``.
Nothing here fills in a hint, a score, or a verification.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

DEFAULT_TIMEOUT_SECONDS = 20.0
MAX_OUTPUT_CHARS = 1_048_576

ENV_MEMORI_CMD = "GARVIS_MEMORI_HINTS_CMD"
ENV_BRIDGE_CMD = "GARVIS_AGI_BRIDGE_CMD"
ENV_VERIFIER_CMD = "GARVIS_THUNDERBIRD_VERIFY_CMD"
ENV_TIMEOUT = "GARVIS_LATTICE_CLI_TIMEOUT"
ENV_MEMORI_DB = "GARVIS_MEMORI_DB"
ENV_MEMORI_REPO = "MEMORI_REPO"
ENV_AGI_REPO = "AGI_REPO"
ENV_THUNDERBIRD_REPO = "THUNDERBIRD_REPO"

_SECRET_EXACT = {
    "AWS_SECRET_ACCESS_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
}
_SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


@dataclass(frozen=True)
class CommandSpec:
    argv: tuple[str, ...]
    timeout: float
    cwd: Path | None = None
    pythonpath: Path | None = None


@dataclass(frozen=True)
class ProcessResult:
    returncode: int | None
    stdout: str
    reason: str


def child_env(pythonpath: Path | None = None) -> dict[str, str]:
    """Copy the process environment without credential variables."""

    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key in _SECRET_EXACT or key.endswith(_SECRET_SUFFIXES):
            continue
        env[key] = value
    if pythonpath is not None:
        previous = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(pythonpath) + (os.pathsep + previous if previous else "")
        )
    return env


def resolve_timeout(override: float | None) -> tuple[float | None, str]:
    """Return a positive finite timeout, or a reason when the setting is unusable."""

    if override is not None:
        if isinstance(override, bool) or not isinstance(override, (int, float)):
            return None, "invalid timeout"
        if not math.isfinite(float(override)) or float(override) <= 0:
            return None, "invalid timeout"
        return float(override), ""
    raw = os.environ.get(ENV_TIMEOUT)
    if raw is None or not raw.strip():
        return DEFAULT_TIMEOUT_SECONDS, ""
    try:
        value = float(raw)
    except ValueError:
        return None, "invalid timeout"
    if not math.isfinite(value) or value <= 0:
        return None, "invalid timeout"
    return value, ""


def _split_command(spec: str) -> tuple[str, ...] | None:
    text = spec.strip()
    if not text:
        return None
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        if (
            isinstance(parsed, list)
            and parsed
            and all(isinstance(item, str) and item for item in parsed)
        ):
            return tuple(parsed)
        return None
    try:
        parts = tuple(shlex.split(text))
    except ValueError:
        return None
    return parts or None


def _repo_path(name: str) -> tuple[Path | None, str]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None, ""
    path = Path(raw).expanduser()
    if not path.is_dir():
        return None, f"{name} is not a directory"
    return path, ""


def _explicit_or_env(
    explicit: Sequence[str] | None,
    env_name: str,
) -> tuple[tuple[str, ...] | None, str, bool]:
    if explicit is not None:
        argv = tuple(explicit)
        if not argv or any(not isinstance(item, str) or not item for item in argv):
            return None, "command is not valid", True
        return argv, "", True
    raw = os.environ.get(env_name)
    if raw is None:
        return None, "", False
    parsed_argv = _split_command(raw)
    if parsed_argv is None:
        return None, "command is not valid", True
    return parsed_argv, "", True


def _finish(
    argv: tuple[str, ...] | None,
    reason: str,
    configured: bool,
    *,
    timeout: float,
    cwd: Path | None = None,
    pythonpath: Path | None = None,
    block_network: bool = False,
) -> tuple[CommandSpec | None, str]:
    if argv is None:
        return None, reason or ("not-connected" if not configured else "command is not valid")
    if block_network and "--allow-network" in argv:
        return None, "network verification is disabled"
    return CommandSpec(argv, timeout, cwd, pythonpath), ""


def resolve_memori_command(
    explicit: Sequence[str] | None = None,
    *,
    timeout_override: float | None = None,
) -> tuple[CommandSpec | None, str]:
    timeout, problem = resolve_timeout(timeout_override)
    if timeout is None:
        return None, problem
    argv, reason, configured = _explicit_or_env(explicit, ENV_MEMORI_CMD)
    if configured or argv is not None:
        return _finish(argv, reason, configured, timeout=timeout)
    repo, repo_reason = _repo_path(ENV_MEMORI_REPO)
    if repo_reason:
        return None, repo_reason
    if repo is None:
        return None, "not-connected"
    return _finish(
        (sys.executable, "-m", "memori.lattice.hints"),
        "",
        True,
        timeout=timeout,
        pythonpath=repo,
    )


def resolve_bridge_command(
    explicit: Sequence[str] | None = None,
    *,
    timeout_override: float | None = None,
) -> tuple[CommandSpec | None, str]:
    timeout, problem = resolve_timeout(timeout_override)
    if timeout is None:
        return None, problem
    argv, reason, configured = _explicit_or_env(explicit, ENV_BRIDGE_CMD)
    if configured or argv is not None:
        return _finish(argv, reason, configured, timeout=timeout)
    repo, repo_reason = _repo_path(ENV_AGI_REPO)
    if repo_reason:
        return None, repo_reason
    if repo is None:
        return None, "not-connected"
    return _finish(
        ("npm", "--silent", "run", "lattice:cycle", "--"),
        "",
        True,
        timeout=timeout,
        cwd=repo,
    )


def resolve_verifier_command(
    explicit: Sequence[str] | None = None,
    *,
    timeout_override: float | None = None,
) -> tuple[CommandSpec | None, str]:
    timeout, problem = resolve_timeout(timeout_override)
    if timeout is None:
        return None, problem
    argv, reason, configured = _explicit_or_env(explicit, ENV_VERIFIER_CMD)
    if configured or argv is not None:
        return _finish(argv, reason, configured, timeout=timeout, block_network=True)
    repo, repo_reason = _repo_path(ENV_THUNDERBIRD_REPO)
    if repo_reason:
        return None, repo_reason
    if repo is None:
        return None, "not-connected"
    return _finish(
        (sys.executable, "-m", "thunderbird.verify"),
        "",
        True,
        timeout=timeout,
        pythonpath=repo,
        block_network=True,
    )


def memori_db(explicit: str | None = None) -> str | None:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    for name in (ENV_MEMORI_DB, "MEMORI_DB"):
        raw = os.environ.get(name, "").strip()
        if raw:
            return raw
    return None


def _drain(stream: object, box: list[bytes], overflow: dict[str, bool], proc: subprocess.Popen[bytes]) -> None:
    """Read one pipe up to the cap, then stop the process."""

    total = 0
    chunks: list[bytes] = []
    try:
        while True:
            block = stream.read(65536)  # type: ignore[attr-defined]
            if not block:
                break
            total += len(block)
            if total > MAX_OUTPUT_CHARS:
                overflow["hit"] = True
                proc.kill()
                break
            chunks.append(block)
    finally:
        box.append(b"".join(chunks))


def run_process(spec: CommandSpec, extra: Sequence[str]) -> ProcessResult:
    """Run ``spec`` plus ``extra`` arguments. Do not use a shell."""

    argv = [*spec.argv, *extra]
    if not spec.argv:
        return ProcessResult(None, "", "command is not configured")
    if "--allow-network" in argv:
        return ProcessResult(None, "", "network verification is disabled")
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(spec.cwd) if spec.cwd is not None else None,
            env=child_env(spec.pythonpath),
        )
    except OSError:
        return ProcessResult(None, "", "command could not start")
    assert proc.stdout is not None and proc.stderr is not None
    stdout_box: list[bytes] = []
    stderr_box: list[bytes] = []
    overflow = {"hit": False}
    readers = (
        threading.Thread(target=_drain, args=(proc.stdout, stdout_box, overflow, proc)),
        threading.Thread(target=_drain, args=(proc.stderr, stderr_box, overflow, proc)),
    )
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        proc.wait(timeout=spec.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        proc.wait(timeout=5)
    for reader in readers:
        reader.join(timeout=5)
    if timed_out:
        return ProcessResult(None, "", "command timed out")
    if overflow["hit"]:
        return ProcessResult(proc.returncode, "", "command output exceeded 1 MiB")
    raw = stdout_box[0] if stdout_box else b""
    try:
        stdout = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ProcessResult(proc.returncode, "", "command output is not UTF-8")
    return ProcessResult(proc.returncode, stdout, "")


def parse_json_document(
    result: ProcessResult,
    *,
    accept_codes: frozenset[int],
) -> tuple[str, object | None, str]:
    """Return status, payload, and reason. Status is ``ok`` or ``unavailable``."""

    if result.reason:
        return "unavailable", None, result.reason
    if result.returncode not in accept_codes:
        return "unavailable", None, f"command exited {result.returncode}"
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return "unavailable", None, "command output is not JSON"
    return "ok", payload, "ok"


def loads_json_or_none(stdout: str) -> object | None:
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return None


def env_mapping() -> Mapping[str, str]:
    """Names a caller can set. Present so tests and docs share one list."""

    return {
        "memori_command": ENV_MEMORI_CMD,
        "bridge_command": ENV_BRIDGE_CMD,
        "verifier_command": ENV_VERIFIER_CMD,
        "timeout": ENV_TIMEOUT,
        "memori_db": ENV_MEMORI_DB,
        "memori_repo": ENV_MEMORI_REPO,
        "agi_repo": ENV_AGI_REPO,
        "thunderbird_repo": ENV_THUNDERBIRD_REPO,
    }
