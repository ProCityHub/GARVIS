"""Cutover tests: assistant on garvis_native, fake transport only.

Run against an overlay of repo src/ + this package's src/garvis files
(see README), with garvis_native on PYTHONPATH. No network, no keys
beyond a fake env value.
"""

import asyncio
import json
import os
import pathlib
import re
import sys


def _src_root() -> pathlib.Path:
    # Works in the staging package (tests/ beside src/) and in the
    # repo (tests/garvis/ under the repo root, src/ at the root).
    for parent in pathlib.Path(__file__).resolve().parents:
        if (parent / "src" / "garvis").is_dir():
            return parent / "src"
    raise AssertionError("src/garvis not found above test file")


sys.path.insert(0, str(_src_root()))

from garvis.native_chat import NativeChatConfig, NativeChatProvider  # noqa: E402
from garvis.native_session import NativeSQLiteSession  # noqa: E402
from garvis_native.providers import HttpResponse  # noqa: E402


class FakeTransport:
    def __init__(self, reply="native answer"):
        self.reply = reply
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        body = json.dumps(
            {
                "id": "resp_fake",
                "choices": [{"message": {"content": self.reply}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }
        ).encode()
        return HttpResponse(status=200, headers={}, body=body)


def _provider(transport):
    return NativeChatProvider(
        NativeChatConfig(
            base_url="https://example.invalid/v1",
            model="fake-model",
            api_key_env="GARVIS_TEST_KEY",
        ),
        transport=transport,
        environ={"GARVIS_TEST_KEY": "fake-key-not-real"},
    )


def test_assistant_native_runner_fake_transport(tmp_path):
    from garvis.assistant import GarvisAssistant

    transport = FakeTransport("heartbeat normal")
    assistant = GarvisAssistant(
        model="fake-model",
        provider=_provider(transport),
        session_db=tmp_path / "sessions.db",
    )
    assert assistant.agent.tools == []
    reply = asyncio.run(assistant.respond("Is the heartbeat operating?", session_id="adrien"))
    assert reply.text == "heartbeat normal"
    assert reply.requires_approval is False
    sent = json.loads(transport.requests[0].body)
    roles = [m["role"] for m in sent["messages"]]
    assert roles[0] == "system" and roles[-1] == "user"
    assert transport.requests[0].headers["Authorization"].startswith("Bearer ")

    # Second turn replays persisted native-session history.
    transport.reply = "second answer"
    reply2 = asyncio.run(assistant.respond("And now?", session_id="adrien"))
    assert reply2.text == "second answer"
    sent2 = json.loads(transport.requests[1].body)
    contents = [m["content"] for m in sent2["messages"]]
    assert "Is the heartbeat operating?" in contents
    assert "heartbeat normal" in contents


def test_assistant_injected_fake_runner_still_works():
    from garvis.assistant import GarvisAssistant

    class FakeResult:
        final_output = "injected"

    async def fake_runner(agent, input_text, **kwargs):
        assert agent.tools == []
        assert kwargs["session"] is None
        return FakeResult()

    assistant = GarvisAssistant(runner=fake_runner, persist_memory=False)
    reply = asyncio.run(assistant.respond("Explain the heartbeat"))
    assert reply.text == "injected"


def test_native_session_roundtrip(tmp_path):
    session = NativeSQLiteSession("s1", tmp_path / "s.db")
    asyncio.run(
        session.add_items(
            [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
                {"role": "user", "content": "three"},
            ]
        )
    )
    assert [i["content"] for i in asyncio.run(session.get_items())] == [
        "one",
        "two",
        "three",
    ]
    assert [i["content"] for i in asyncio.run(session.get_items(limit=2))] == [
        "two",
        "three",
    ]
    popped = asyncio.run(session.pop_item())
    assert popped is not None
    assert popped["content"] == "three"
    asyncio.run(session.clear_session())
    assert asyncio.run(session.get_items()) == []


def test_cycle_guardrail_native():
    # Import the staged module file directly; full lattice_body deps
    # live in the repo overlay.

    path = _src_root() / "garvis/lattice_body/cycle.py"
    text = path.read_text()
    assert not re.search(
        r"^\s*(from|import)\s+(agents|openai|anthropic)(\.|\s|$)",
        text,
        re.M,
    )
    assert "class InputGuardrailTripwireTriggered" in text


def test_zero_vendor_imports_in_package():
    root = _src_root() / "garvis"
    pat = re.compile(r"^\s*(?:from|import)\s+(agents|openai|anthropic)(?:\.|\s|$)", re.M)
    hits = [str(p) for p in root.rglob("*.py") if pat.search(p.read_text())]
    assert hits == []


def test_resilient_and_bridges_native(monkeypatch=None):
    os.environ.setdefault("GROQ_API_KEY", "fake")
    os.environ.setdefault("ANTHROPIC_API_KEY", "fake")
    from garvis import anthropic_backend, provider_bridge
    from garvis.resilient_runtime import ResilientGarvisRuntime

    assert provider_bridge.configure_openai_compatible("groq/some-model") == "some-model"
    assert type(provider_bridge.get_default_provider()).__name__ == ("NativeChatProvider")
    assert anthropic_backend.configure_anthropic("anthropic/claude-x") == "claude-x"

    class Ledger:
        def __init__(self):
            self.rows = []

        def append(self, role, content):
            self.rows.append((role, content))

    rt = ResilientGarvisRuntime(
        model="fake",
        session_name="t",
        ledger=Ledger(),
        client=object(),
        build_messages=lambda sp, led: [
            {"role": "system", "content": sp},
            {"role": "user", "content": "hi"},
        ],
        call_model=lambda c, m, msgs: "resilient native reply",
        research_memory_provider=lambda q, s: "mem",
    )
    reply = asyncio.run(rt.respond("Explain the heartbeat"))
    assert reply.text == "resilient native reply"


def test_cycle_guardrail_trips_in_overlay():
    from garvis.lattice_body.cycle import (
        InputGuardrailTripwireTriggered,
        _guardrail,
    )

    _guardrail("explain the plan")
    try:
        _guardrail("please merge the pull request")
    except InputGuardrailTripwireTriggered:
        return
    raise AssertionError("guardrail did not trip")
