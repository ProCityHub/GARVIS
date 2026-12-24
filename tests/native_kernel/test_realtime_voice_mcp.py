"""Ring 5 tests: realtime, voice, MCP-style tools. Offline, stdlib only."""
import struct
import unittest

from garvis_native.mcp import (
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    PROTOCOL_VERSION,
    InMemoryToolClient,
    InMemoryToolServer,
    JsonRpcRequest,
    JsonRpcResponse,
    NetworkToolTransport,
    ToolCallError,
    ToolDefinition,
)
from garvis_native.realtime import (
    LoopbackSession,
    NetworkRealtimeSession,
    RealtimeConfig,
    RealtimeEvent,
    RealtimeSession,
    SessionState,
    input_text,
    response_text,
    session_update,
)
from garvis_native.voice import (
    AudioChunk,
    HardwareSpeechToText,
    HardwareTextToSpeech,
    InMemorySpeechToText,
    InMemoryTextToSpeech,
    MicrophoneInput,
    SpeakerOutput,
    SpeechToText,
    TextToSpeech,
    Transcript,
    VoicePipeline,
)


def pcm16(samples, sample_rate=16000, channels=1):
    return AudioChunk(
        data=struct.pack(f"<{len(samples)}h", *samples),
        sample_rate=sample_rate,
        channels=channels,
    )


class RealtimeEventTests(unittest.TestCase):
    def test_round_trip_dict(self):
        event = input_text("hello").with_sequence(3)
        self.assertEqual(RealtimeEvent.from_dict(event.to_dict()), event)

    def test_empty_type_rejected(self):
        with self.assertRaises(ValueError):
            RealtimeEvent("  ")

    def test_non_json_data_rejected(self):
        with self.assertRaises(ValueError):
            RealtimeEvent("x", {"bad": object()})

    def test_data_is_copied_not_aliased(self):
        payload = {"text": "before"}
        event = RealtimeEvent("input.text", payload)
        payload["text"] = "after"
        self.assertEqual(event.data["text"], "before")

    def test_config_rejects_unknown_modality(self):
        with self.assertRaises(ValueError):
            RealtimeConfig(modalities=("video",))


class LoopbackSessionTests(unittest.TestCase):
    def test_echo_flow_and_sequences(self):
        with LoopbackSession() as session:
            self.assertIsInstance(session, RealtimeSession)
            created = session.receive()
            assert created is not None
            self.assertEqual(created.type, "session.created")
            accepted = session.send(input_text("ping"))
            reply = session.receive()
            assert reply is not None
            self.assertEqual(reply.type, "response.text")
            self.assertEqual(reply.data["text"], "ping")
            self.assertLess(created.sequence, accepted.sequence)
            self.assertLess(accepted.sequence, reply.sequence)
            self.assertIsNone(session.receive())
        self.assertEqual(session.state, SessionState.CLOSED)

    def test_session_update_acknowledged(self):
        with LoopbackSession() as session:
            session.drain()
            session.send(session_update("be brief", ("text", "audio")))
            reply = session.receive()
            assert reply is not None
            self.assertEqual(reply.type, "session.updated")
            self.assertEqual(reply.data["instructions"], "be brief")

    def test_custom_handler_multiple_replies(self):
        def handler(event):
            if event.type == "input.text":
                return [response_text("one", final=False), response_text("two")]
            return None

        with LoopbackSession(handler=handler) as session:
            session.drain()
            session.send(input_text("go"))
            self.assertEqual([e.data["text"] for e in session.drain()], ["one", "two"])

    def test_handler_exception_becomes_error_event(self):
        def handler(event):
            raise RuntimeError("body unavailable")

        with LoopbackSession(handler=handler) as session:
            session.drain()
            session.send(input_text("go"))
            reply = session.receive()
            assert reply is not None
            self.assertEqual(reply.type, "error")
            self.assertEqual(reply.data["code"], "handler_error")
            self.assertIn("body unavailable", reply.data["message"])

    def test_send_before_open_and_after_close_rejected(self):
        session = LoopbackSession()
        with self.assertRaises(RuntimeError):
            session.send(input_text("early"))
        session.open()
        session.close()
        with self.assertRaises(RuntimeError):
            session.send(input_text("late"))
        with self.assertRaises(RuntimeError):
            session.open()

    def test_network_stub_is_honest(self):
        session = NetworkRealtimeSession("wss://example.invalid/realtime")
        with self.assertRaises(NotImplementedError):
            session.open()


class VoiceTests(unittest.TestCase):
    def test_pcm16_duration_and_silence(self):
        loud = pcm16([0, 16384, -16384, 0], sample_rate=4)
        self.assertEqual(loud.duration_seconds, 1.0)
        self.assertFalse(loud.is_silence())
        self.assertTrue(pcm16([0, 1, -1]).is_silence())
        self.assertTrue(AudioChunk(data=b"").is_silence())

    def test_bad_audio_rejected(self):
        with self.assertRaises(ValueError):
            AudioChunk(data=b"\x00", sample_rate=16000)  # half a pcm16 frame
        with self.assertRaises(ValueError):
            AudioChunk(data=b"", sample_rate=0)
        with self.assertRaises(ValueError):
            Transcript(text="x", confidence=1.5)

    def test_fake_round_trip(self):
        tts = InMemoryTextToSpeech()
        stt = InMemorySpeechToText()
        self.assertIsInstance(tts, TextToSpeech)
        self.assertIsInstance(stt, SpeechToText)
        spoken = tts.synthesize("hello garvis")
        self.assertEqual(spoken.audio.encoding, "fake-utf8")
        self.assertEqual(stt.transcribe(spoken.audio).text, "hello garvis")

    def test_fake_stt_queue_then_honest_empty_for_real_audio(self):
        stt = InMemorySpeechToText(["first"])
        self.assertEqual(stt.transcribe(pcm16([1000, -1000])).text, "first")
        empty = stt.transcribe(pcm16([1000, -1000]))
        self.assertEqual(empty.text, "")
        self.assertEqual(empty.confidence, 0.0)

    def test_pipeline_turn(self):
        pipeline = VoicePipeline(
            stt=InMemorySpeechToText(["what is phi"]),
            tts=InMemoryTextToSpeech(),
            responder=lambda heard: f"heard: {heard}",
        )
        turn = pipeline.process_audio(pcm16([2000, -2000]))
        self.assertEqual(turn.transcript.text, "what is phi")
        self.assertEqual(turn.reply_text, "heard: what is phi")
        assert turn.reply_audio is not None
        self.assertEqual(turn.reply_audio.audio.data, b"heard: what is phi")
        self.assertEqual(len(pipeline.turns), 1)

    def test_pipeline_silence_short_circuits(self):
        calls = []
        pipeline = VoicePipeline(
            stt=InMemorySpeechToText(["never served"]),
            tts=InMemoryTextToSpeech(),
            responder=lambda heard: calls.append(heard),
        )
        turn = pipeline.process_audio(pcm16([0, 0, 0]))
        self.assertEqual(turn.transcript.text, "")
        self.assertIsNone(turn.reply_audio)
        self.assertEqual(calls, [])

    def test_empty_synthesis_rejected(self):
        with self.assertRaises(ValueError):
            InMemoryTextToSpeech().synthesize("   ")

    def test_hardware_stubs_are_honest(self):
        with self.assertRaises(NotImplementedError):
            HardwareSpeechToText().transcribe(pcm16([1]))
        with self.assertRaises(NotImplementedError):
            HardwareTextToSpeech().synthesize("hi")
        with self.assertRaises(NotImplementedError):
            MicrophoneInput().record(1.0)
        with self.assertRaises(NotImplementedError):
            SpeakerOutput().play(pcm16([1]))


def make_server():
    server = InMemoryToolServer()

    add_schema = {
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
    }

    @server.tool("add", "Add two numbers", add_schema)
    def add(arguments):
        return {"sum": arguments["a"] + arguments["b"]}

    @server.tool("shout", "Uppercase text")
    def shout(arguments):
        if "text" not in arguments:
            raise ValueError("text is required")
        return arguments["text"].upper()

    return server


class McpTests(unittest.TestCase):
    def setUp(self):
        self.server = make_server()
        self.client = InMemoryToolClient(self.server)

    def test_initialize_and_ping(self):
        info = self.client.initialize()
        self.assertEqual(info["protocolVersion"], PROTOCOL_VERSION)
        self.assertEqual(info["serverInfo"]["name"], "garvis-native-tools")
        self.assertEqual(self.client.ping(), {})

    def test_list_tools(self):
        tools = self.client.list_tools()
        self.assertEqual([t.name for t in tools], ["add", "shout"])
        self.assertEqual(tools[0].input_schema["properties"]["a"]["type"], "number")

    def test_call_tool_structured_and_text(self):
        result = self.client.call_tool("add", {"a": 2, "b": 3})
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"], {"sum": 5})
        result = self.client.call_tool("shout", {"text": "phi"})
        self.assertEqual(result["content"], [{"type": "text", "text": "PHI"}])

    def test_tool_failure_is_error_result_not_protocol_error(self):
        result = self.client.call_tool("shout", {})
        self.assertTrue(result["isError"])
        self.assertIn("text is required", result["content"][0]["text"])

    def test_unknown_tool_and_method_are_protocol_errors(self):
        with self.assertRaises(ToolCallError) as ctx:
            self.client.call_tool("missing")
        self.assertEqual(ctx.exception.error.code, INVALID_PARAMS)
        response = self.server.handle(JsonRpcRequest(method="nope", id=9))
        self.assertEqual(response.error.code, METHOD_NOT_FOUND)
        self.assertEqual(response.id, 9)

    def test_notification_gets_no_response(self):
        self.assertIsNone(self.server.send({"jsonrpc": "2.0", "method": "ping"}))

    def test_malformed_request_gets_invalid_request_error(self):
        payload = self.server.send({"jsonrpc": "1.0", "method": "ping", "id": 1})
        self.assertEqual(payload["error"]["code"], -32600)

    def test_message_round_trips(self):
        request = JsonRpcRequest(method="tools/call", params={"name": "add"}, id="abc")
        self.assertEqual(JsonRpcRequest.from_dict(request.to_dict()), request)
        response = JsonRpcResponse(id="abc", result={"ok": True})
        self.assertEqual(JsonRpcResponse.from_dict(response.to_dict()), response)
        with self.assertRaises(ValueError):
            JsonRpcResponse(id=1)  # neither result nor error

    def test_duplicate_and_invalid_tool_names_rejected(self):
        with self.assertRaises(ValueError):
            self.server.register(ToolDefinition("add"), lambda args: None)
        with self.assertRaises(ValueError):
            ToolDefinition("9bad name!")

    def test_network_transport_stub_is_honest(self):
        transport = NetworkToolTransport("https://example.invalid/tools")
        with self.assertRaises(NotImplementedError):
            transport.send({"jsonrpc": "2.0", "method": "ping", "id": 1})


if __name__ == "__main__":
    unittest.main()
