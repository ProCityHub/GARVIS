"""Lattice CLI adapters. Fixtures stand in for Memori, AGI, and THUNDERBIRD."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from garvis.article_xix_math import positive
from garvis.lattice_body.bridge_client import positive_domain_c
from garvis.lattice_body.cli_process import child_env, resolve_bridge_command
from garvis.lattice_body.memory_hints import MemoriSdkHintProvider, _hint_from_cli
from garvis.lattice_body.scoring import axes_from_items
from garvis.lattice_body.shapes import export_journal_entry
from garvis.lattice_body.verifier import _from_thunderbird
from garvis.lattice_contract import (
    SCHEMAS_COMMIT,
    UPSTREAM_MAIN,
    validate as contract_validate,
    validate_bridge_cycle,
    validate_bridge_hints,
    validate_memory_hint,
    validate_schedule_advice,
)
from hypercube_brain.core import coherence as canonical_coherence
from tests.garvis.test_lattice_body import _input

_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "lattice"
_FAKE = _FIXTURES / "fake_cli.py"


@pytest.fixture(autouse=True)
def _clear_lattice_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "GARVIS_MEMORI_HINTS_CMD",
        "GARVIS_AGI_BRIDGE_CMD",
        "GARVIS_THUNDERBIRD_VERIFY_CMD",
        "GARVIS_LATTICE_CLI_TIMEOUT",
        "GARVIS_MEMORI_DB",
        "MEMORI_DB",
        "MEMORI_REPO",
        "AGI_REPO",
        "THUNDERBIRD_REPO",
        "LATTICE_FIXTURE",
        "LATTICE_FIXTURE_CODE",
        "LATTICE_ARGV_OUT",
        "GARVIS_LOCAL_MODEL",
        "GARVIS_LLAMA_CHAT",
        "GARVIS_REMOTE_MODEL",
        "GARVIS_LATTICE_PROVIDER",
        "GROQ_API_KEY",
        "XAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GARVIS_COMPAT_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def _command() -> tuple[str, ...]:
    return (sys.executable, str(_FAKE))


def _use_fixture(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    *,
    code: str = "0",
    argv_out: Path | None = None,
) -> None:
    monkeypatch.setenv("LATTICE_FIXTURE", str(_FIXTURES / name))
    monkeypatch.setenv("LATTICE_FIXTURE_CODE", code)
    if argv_out is not None:
        monkeypatch.setenv("LATTICE_ARGV_OUT", str(argv_out))


def test_vendored_schemas_match_the_agi_commit() -> None:
    root = Path(contract_validate.__file__).resolve().parent
    source = json.loads((root / "SOURCE.json").read_text(encoding="utf-8"))
    assert source["schemas_commit"] == SCHEMAS_COMMIT
    assert source["main"] == UPSTREAM_MAIN
    assert SCHEMAS_COMMIT == "1ad1808a70122b225e7a20af3a03499df816c287"
    assert "lattice_constants.json" in source["omitted"]
    schema_dir = root / "schemas"
    assert not (schema_dir / "lattice_constants.json").exists()
    for name, digest in source["files"].items():
        data = (schema_dir / name).read_bytes()
        blob = f"blob {len(data)}\0".encode() + data
        assert hashlib.sha1(blob).hexdigest() == digest


def test_contract_rejects_bad_documents() -> None:
    hint = {
        "text": "kept",
        "evidence": ["note.txt"],
        "verified": True,
        "source_id": "s",
        "refs": ["fj-1"],
    }
    assert validate_memory_hint(hint) == []
    unverified = dict(hint)
    unverified["evidence"] = []
    unverified["verified"] = True
    assert validate_memory_hint(unverified)
    assert (
        validate_schedule_advice(
            {"next_delay_s": 5, "policy": "fibonacci", "attempt": 1, "cap": 144}
        )
        == []
    )
    assert validate_schedule_advice(
        {"next_delay_s": 200, "policy": "fibonacci", "attempt": 1, "cap": 144}
    )
    cycle = json.loads((_FIXTURES / "bridge_cycle.json").read_text(encoding="utf-8"))
    assert validate_bridge_cycle(cycle) == []
    cycle["C"] = True
    assert validate_bridge_cycle(cycle)
    assert validate_bridge_hints([hint]) == []
    assert validate_bridge_cycle([hint])


def test_positive_domain_has_no_epsilon_floor() -> None:
    assert positive_domain_c({"O": 0, "A": 1, "B": 1, "C": 0}) is None
    assert positive_domain_c({"O": 1, "A": -1, "B": 1, "C": 1}) is None
    assert positive_domain_c({"O": 1, "A": 1, "B": float("nan"), "C": 1}) is None
    assert positive_domain_c({"A": 1, "B": 1, "C": 1}) is None
    assert positive_domain_c({"O": 1, "A": 1, "B": 1, "C": 0.25}) == 0.25
    with pytest.raises(ValueError):
        positive(0)


def test_legacy_hint_and_journal_shapes() -> None:
    hint = _hint_from_cli({"text": "legacy hint", "evidence": "note.txt", "verified": True})
    assert hint is not None
    assert hint.evidence_list() == ["note.txt"]
    assert hint.verified is True
    document = hint.as_contract()
    assert document["evidence"] == ["note.txt"]
    assert document["source_id"] == ""
    assert validate_memory_hint(document) == []
    withheld = _hint_from_cli(
        {"text": "claimed", "evidence": [], "verified": True, "source_id": "s", "refs": []}
    )
    assert withheld is not None
    assert withheld.verified is False
    assert _hint_from_cli({"text": 3}) is None

    legacy = {
        "kind": "handoff",
        "text": "take the note",
        "evidence": "note.txt",
        "verified": True,
        "handoff_to": "OTHER",
        "refs": ["fj-1"],
        "evidence_opened": True,
    }
    current = {
        "kind": "handoff",
        "text": "leave it",
        "evidence": ["other.txt"],
        "verified": False,
        "to": "GARVIS",
        "evidence_opened": True,
    }
    observed, acted, linked = axes_from_items([legacy, current])
    assert observed == 1
    assert acted == 0.5
    assert linked == 1
    exported = export_journal_entry(
        legacy,
        entry_id="fj-1",
        ts="2026-12-05T00:00:00Z",
        agent="GARVIS",
        cycle=2,
        confidence=0.5,
    )
    assert exported is not None
    assert exported["evidence"] == ["note.txt"]
    assert exported["to"] == "OTHER"
    assert "handoff_to" not in exported
    assert "evidence_opened" not in exported
    assert (
        export_journal_entry(
            legacy,
            entry_id="fj-1",
            ts="2026-12-05T00:00:00Z",
            agent="GARVIS",
            cycle=2,
            confidence=None,
        )
        is None
    )


def test_child_env_drops_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    env = child_env(None)
    assert "OPENAI_API_KEY" not in env
    assert "GITHUB_TOKEN" not in env
    assert "sk-secret-value" not in env.values()


def test_memori_cli_reads_a_legacy_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv_out = tmp_path / "argv.txt"
    _use_fixture(monkeypatch, "memori_hints.json", argv_out=argv_out)
    provider = MemoriSdkHintProvider(
        _command(),
        db=str(tmp_path / "memori.db"),
        timeout=5,
    )
    hints = provider.retrieve("fixture lattice note", max_hints=4)
    assert provider.status == "ok"
    assert provider.sdk_calls == 1
    assert provider.network_calls == 0
    assert [hint.text for hint in hints] == ["fixture lattice note was recorded earlier"]
    assert hints[0].evidence_list() == ["evidence.txt"]
    argv = argv_out.read_text(encoding="utf-8").splitlines()
    assert "--query" in argv
    assert "--k" in argv
    assert "4" in argv
    assert "--json" in argv
    assert "--db" in argv
    assert "--allow-network" not in argv


def test_unconfigured_provider_does_not_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("subprocess must not run")

    monkeypatch.setattr("garvis.lattice_body.cli_process.subprocess.run", explode)
    quiet = MemoriSdkHintProvider()
    assert quiet.retrieve("fixture") == []
    assert quiet.sdk_calls == 0
    assert quiet.status == "unavailable"


def test_unconfigured_and_broken_clis_stay_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = MemoriSdkHintProvider(command=("/nonexistent/memori-hints",), timeout=2)
    assert missing.retrieve("fixture") == []
    assert missing.status_reason == "command could not start"

    sleep = tmp_path / "sleep.py"
    sleep.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    slow = MemoriSdkHintProvider(command=(sys.executable, str(sleep)), timeout=0.2)
    assert slow.retrieve("fixture") == []
    assert slow.status_reason == "command timed out"

    monkeypatch.setenv("GARVIS_LATTICE_CLI_TIMEOUT", "nope")
    blocked = MemoriSdkHintProvider(command=_command())
    assert blocked.retrieve("fixture") == []
    assert blocked.status_reason == "invalid timeout"


def test_bridge_score_uses_json_and_keeps_journal_axes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("RSI must not be updated from the lattice adapter")

    monkeypatch.setattr("garvis.article_xix_math.rsi_transition", boom)
    monkeypatch.setattr("garvis.article_xix_learning.replay_math", boom)
    _use_fixture(monkeypatch, "bridge_cycle.json", code="1")
    result = run_with_bridge(tmp_path)
    assert result.bridge_status == "scored"
    assert result.echo_status == "measured"
    assert result.echo_link is True
    assert result.bridge_cycle is not None
    assert result.bridge_cycle["C"] == 0.25
    assert result.positive_domain_c == 0.25
    assert result.rsi_updated is False
    assert result.scores["c"] == canonical_coherence(
        float(result.scores["o"]),
        float(result.scores["a"]),
        float(result.scores["b"]),
    )
    digest = (Path(result.output_dir) / "lattice-digest.md").read_text(encoding="utf-8")
    assert "Echo prior-memory link: true" in digest
    assert "bridge C: 0.25" in digest
    assert "RSI updated: false" in digest


def test_zero_bridge_inputs_leave_positive_domain_undefined(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_fixture(monkeypatch, "bridge_cycle_zero.json")
    result = run_with_bridge(tmp_path)
    assert result.bridge_status == "scored"
    assert result.echo_link is False
    assert result.echo_status == "measured"
    assert result.bridge_cycle is not None
    assert result.bridge_cycle["C"] == 0
    assert result.positive_domain_c is None
    assert result.scores["c"] == canonical_coherence(
        float(result.scores["o"]),
        float(result.scores["a"]),
        float(result.scores["b"]),
    )
    digest = (Path(result.output_dir) / "lattice-digest.md").read_text(encoding="utf-8")
    assert "positive-domain C: undefined" in digest
    assert "Echo prior-memory link: false" in digest


def test_invalid_bridge_json_does_not_invent_a_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"C": 0.2}\n', encoding="utf-8")
    monkeypatch.setenv("LATTICE_FIXTURE", str(bad))
    monkeypatch.setenv("LATTICE_FIXTURE_CODE", "0")
    result = run_with_bridge(tmp_path)
    assert result.bridge_status == "unavailable"
    assert result.echo_link is None
    assert result.bridge_cycle is None
    assert result.positive_domain_c is None
    assert result.scores["c"] == canonical_coherence(
        float(result.scores["o"]),
        float(result.scores["a"]),
        float(result.scores["b"]),
    )


def test_thunderbird_result_and_local_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv_out = tmp_path / "argv.txt"
    _use_fixture(monkeypatch, "thunderbird_fail.json", code="1", argv_out=argv_out)
    failed = run_with_verifier(tmp_path)
    assert failed.verifier_route == "thunderbird"
    assert any(
        item["route"] == "thunderbird" and item["ok"] is False for item in failed.verifications
    )
    assert "--allow-network" not in argv_out.read_text(encoding="utf-8")
    assert "--claims" in argv_out.read_text(encoding="utf-8")

    monkeypatch.setenv("LATTICE_FIXTURE_CODE", "2")
    fallback_dir = tmp_path / "fallback"
    fallback_dir.mkdir()
    fell_back = run_with_verifier(fallback_dir)
    assert fell_back.verifier_route == "fallback"
    matched = next(item for item in fell_back.verifications if item["ok"] is True)
    assert matched["route"] == "fallback"
    assert matched["method"] == "substring"


def run_with_bridge(tmp_path: Path):
    from garvis.lattice_body import run_lattice_cycle

    return run_lattice_cycle(
        _input(
            tmp_path,
            bridge_command=_command(),
            cli_timeout=5,
        )
    )


def run_with_verifier(tmp_path: Path):
    from garvis.lattice_body import run_lattice_cycle

    return run_lattice_cycle(
        _input(
            tmp_path,
            verifier_command=_command(),
            cli_timeout=5,
        )
    )


def test_network_verification_flag_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from garvis.lattice_body import run_lattice_cycle

    monkeypatch.delenv("LATTICE_FIXTURE", raising=False)
    result = run_lattice_cycle(
        _input(
            tmp_path,
            verifier_command=(*_command(), "--allow-network"),
            cli_timeout=5,
        )
    )
    assert result.verifier_route == "fallback"
    assert os.environ.get("LATTICE_ARGV_OUT") is None


def test_malformed_command_and_bridge_npm_are_contained(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GARVIS_MEMORI_HINTS_CMD", "python -m 'unterminated")
    broken = MemoriSdkHintProvider()
    assert broken.retrieve("fixture") == []
    assert broken.status_reason == "command is not valid"

    monkeypatch.setenv("AGI_REPO", str(tmp_path))
    spec, reason = resolve_bridge_command()
    assert reason == ""
    assert spec is not None
    assert spec.argv[:4] == ("npm", "--silent", "run", "lattice:cycle")


def test_cli_output_limits_and_decoding(tmp_path: Path) -> None:
    noisy = tmp_path / "noisy.py"
    noisy.write_text("import sys\nsys.stdout.write('x' * 2000000)\n", encoding="utf-8")
    huge = MemoriSdkHintProvider(command=(sys.executable, str(noisy)), timeout=5)
    assert huge.retrieve("fixture") == []
    assert huge.status_reason == "command output exceeded 1 MiB"

    binary = tmp_path / "binary.py"
    binary.write_text(
        "import sys\nsys.stdout.buffer.write(bytes([255]))\n",
        encoding="utf-8",
    )
    raw = MemoriSdkHintProvider(command=(sys.executable, str(binary)), timeout=5)
    assert raw.retrieve("fixture") == []
    assert raw.status_reason == "command output is not UTF-8"

    stderr_noise = tmp_path / "stderr.py"
    stderr_noise.write_text(
        "import sys\nsys.stderr.buffer.write(bytes([255]))\nsys.stdout.write('[]')\n",
        encoding="utf-8",
    )
    kept = MemoriSdkHintProvider(command=(sys.executable, str(stderr_noise)), timeout=5)
    assert kept.retrieve("fixture") == []
    assert kept.status == "ok"


def test_undetermined_external_check_stays_unopened() -> None:
    result = _from_thunderbird(
        {
            "claim": "missing",
            "status": "cannot_determine",
            "method": "exists",
            "evidence": [],
        },
        "missing.txt",
    )
    assert result is not None
    assert result.method == "unopened"
    assert result.reason == "cannot determine"


def test_large_integers_do_not_overflow_validation() -> None:
    huge = 10**400
    assert (
        validate_schedule_advice(
            {"next_delay_s": 5, "policy": "fibonacci", "attempt": huge, "cap": 144}
        )
        == []
    )
    cycle = json.loads((_FIXTURES / "bridge_cycle.json").read_text(encoding="utf-8"))
    cycle["O"] = huge
    assert validate_bridge_cycle(cycle)
