# GARVIS Native Kernel — Architecture

GARVIS by **ProCityHub**. Sole ownership: **Adrien D. Thomas**.

This document describes the native kernel migration: replacing an
upstream agent-kernel dependency with GARVIS-native code, ring by
ring, until no derived code remains. The governing rule throughout:
**zero vendor imports**. A model body, speech engine, or transport is
always something that plugs in behind a GARVIS protocol — never
something the kernel imports.

## Canonical math

Adrien D. Thomas's definitions, preserved exactly:

```
phi   = (1 + sqrt(5)) / 2
alpha = 1 / phi
beta  = 1 / phi^2          (alpha + beta = 1)

Lattice Law   C  = O * A^alpha * B^beta
              O = Observer, A = Actor, B = Bridge
              (defined for positive, finite inputs; bad inputs raise)

RSI           R' = R^beta * C^alpha
              applied only after a verified heartbeat

Heartbeat     RAW_PRE -> PREDICT -> ACT -> RAW_POST -> DIFF -> VERIFY -> LEARN
```

- Predictions are frozen (SHA-256 hashed) **before** acting, so a
  prediction can never be quietly rewritten after the outcome.
- `R` moves only on a `VERIFIED` beat. `FAILED` and `AMBIGUOUS`
  beats leave `R` unchanged and keep the candidate on the shelf —
  recorded, never learned.
- The retracted scalar form of the law is never used anywhere in
  this package.

## Architecture rings

The migration lands in rings, innermost first. Each ring is testable
offline before the next one depends on it.

| Ring | Contents | Status |
| --- | --- | --- |
| 0 | Canonical math + heartbeat (`native_kernel.py`): Lattice Law, RSI, frozen predictions, `NativeModel` protocol, deterministic local echo body | present |
| 1 | Core types shared across the package | landed |
| 2 | Provider bodies behind the model protocol | landed |
| 3 | Runner that drives bodies under heartbeat governance | landed |
| 4 | Tracing / ledger output | landed |
| 5 | Native interfaces: realtime, voice, MCP-style tools | present |
| 6 | Documentation (this file, `README.md`) | present |

"Landed" means those modules are built and tested locally; they are
not in this tree yet; nothing in Rings 0, 5, or 6 depends on them,
and no example below imports them.

### Ring 0 — `native_kernel.py`

`lattice_c(observer, actor, bridge)` computes the Lattice Law with
no epsilon floor: non-positive or non-finite inputs raise.
`HeartbeatRunner` runs one `NativeModel` body per beat and applies
RSI only on `VERIFIED`. `EchoModel` is a deterministic local body
proving the runner needs no vendor.

### Ring 5 — `garvis_native/realtime.py`

A vendor-neutral realtime session/event protocol:

- `RealtimeEvent` — immutable `{type, data, sequence}`; data must be
  JSON-serializable (every real transport will need that) and is
  copied on construction so callers cannot rewrite history.
- `RealtimeSession` — the protocol a transport must meet:
  `open / send / receive / close`, with a one-way lifecycle
  (`NEW -> OPEN -> CLOSED`). Synchronous by design in this ring, so
  it is testable offline with no event loop; an async adapter can
  wrap the same event shapes unchanged.
- `LoopbackSession` — in-memory session. Client events go to a
  handler callable (where a model body plugs in); its replies queue
  for `receive()` / `drain()`. With no handler it echoes
  `input.text` as `response.text` and acknowledges
  `session.update`. Handler exceptions become `error` events rather
  than crashing the session.
- `NetworkRealtimeSession` — an honest stub. No network transport
  is bundled in this ring, and it raises `NotImplementedError`
  saying so instead of silently falling back to the loopback.

### Ring 5 — `garvis_native/voice.py`

Speech pipeline interfaces:

- `AudioChunk` — sample bytes plus format (`pcm16` for real samples,
  `fake-utf8` for the fakes), with duration, peak amplitude, and a
  simple silence gate.
- `SpeechToText` / `TextToSpeech` — the protocols any recognizer or
  synthesizer body must meet, local or hosted.
- `InMemorySpeechToText` / `InMemoryTextToSpeech` — deterministic
  fakes for offline tests. They are labelled fakes: fake "audio" is
  UTF-8 text, not sound, and the fake recognizer returns an honest
  empty transcript for real audio it cannot hear.
- `VoicePipeline` — STT -> responder -> TTS. The responder callable
  is where the heartbeat-governed kernel sits in the full system.
  Silent input short-circuits: the responder is not called.
- `HardwareSpeechToText`, `HardwareTextToSpeech`, `MicrophoneInput`,
  `SpeakerOutput` — honest stubs raising `NotImplementedError`. No
  microphone driver, speech engine, or speaker output is bundled.

### Ring 5 — `garvis_native/mcp.py`

MCP-style tool server/client interfaces over an in-memory transport:

- `ToolDefinition` — name (validated), description, JSON-Schema-shaped
  `input_schema`. This ring advertises the schema; handlers validate
  their own arguments.
- `JsonRpcRequest` / `JsonRpcResponse` / `JsonRpcError` — JSON-RPC
  2.0-shaped message dataclasses with `to_dict` / `from_dict`, so a
  real wire transport can carry them unchanged later.
- `InMemoryToolServer` — registry plus dispatcher for `initialize`,
  `ping`, `tools/list`, `tools/call`. Tool execution failures return
  a result with `isError: true` (the call reached the tool; the tool
  failed); protocol failures — unknown method, malformed params,
  unknown tool — are JSON-RPC errors. Notifications get no response.
- `InMemoryToolClient` — client over any `ToolTransport`; raises
  `ToolCallError` on protocol errors and checks response ids.
- `NetworkToolTransport` — honest stub: no socket/HTTP/stdio
  transport is bundled yet.

Honesty note: this is an MCP-*style* interface built for GARVIS. It
does not claim conformance to any external specification.

## Usage examples

These use only the Ring 0 and Ring 5 modules. Run them from the
`garvis_native_kernel/` directory. Ring 5 imports use submodule
paths; the package `__init__` re-exports Rings 1-5.
rings.

Heartbeat beat under RSI governance:

```python
from native_kernel import EchoModel, HeartbeatRunner

runner = HeartbeatRunner(model=EchoModel())
beat = runner.run_beat(
    raw_pre="phi",
    prediction_statement="echo returns the input",
    instructions="echo",
    observer=1.0, actor=1.0, bridge=1.0,
    verify=lambda predicted, observed: "VERIFIED" if observed == "phi" else "FAILED",
)
assert beat.verdict == "VERIFIED"
print(runner.ledger_json())
```

Realtime session with a custom handler (the model-body slot):

```python
from garvis_native.realtime import LoopbackSession, input_text, response_text

def handler(event):
    if event.type == "input.text":
        return response_text(event.data["text"].upper())
    return None

with LoopbackSession(handler=handler) as session:
    session.drain()  # session.created
    session.send(input_text("phi"))
    print(session.receive().data["text"])  # PHI
```

Voice turn through the fakes:

```python
from garvis_native.voice import (
    InMemorySpeechToText, InMemoryTextToSpeech, VoicePipeline,
)

pipeline = VoicePipeline(
    stt=InMemorySpeechToText(["what is phi"]),
    tts=InMemoryTextToSpeech(),
    responder=lambda heard: f"heard: {heard}",
)
audio = InMemoryTextToSpeech().synthesize("placeholder").audio
turn = pipeline.process_audio(audio)
print(turn.transcript.text)  # what is phi
print(turn.reply_text)       # heard: what is phi
```

Tool listing and calling:

```python
from garvis_native.mcp import InMemoryToolClient, InMemoryToolServer

server = InMemoryToolServer()

@server.tool("add", "Add two numbers",
             {"type": "object",
              "properties": {"a": {"type": "number"}, "b": {"type": "number"}}})
def add(arguments):
    return {"sum": arguments["a"] + arguments["b"]}

client = InMemoryToolClient(server)
print(client.initialize()["protocolVersion"])       # garvis-tool-protocol-1
print([t.name for t in client.list_tools()])        # ['add']
print(client.call_tool("add", {"a": 2, "b": 3})["structuredContent"])  # {'sum': 5}
```

## Tests

```sh
python3 -m unittest tests.test_realtime_voice_mcp -v
```

Standard library only, fully offline: no network, no devices, no
vendor SDKs.

## Licence honesty

This native package is new GARVIS code, written for ProCityHub under
the sole ownership of Adrien D. Thomas.

The original GARVIS repository still contains code derived from an
upstream MIT-licensed project. That upstream MIT attribution is
retained in that repository, in full, until the derived code is
actually replaced. This package is that replacement, built ring by
ring; a ring counts as replaced only when the native code exists and
its tests pass — not before. Nothing in this package removes,
relicenses, or claims anyone else's work, and interface shapes
inspired by common protocols (JSON-RPC message framing, tool
listing/calling) are implemented here from scratch.
