"""Ring 1 (types) + Ring 2 (providers) tests.

ProCityHub / Adrien D. Thomas. No real network: the HTTP provider is
exercised only through an injected fake transport.
"""
from __future__ import annotations

import ast
import json
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, cast

from garvis_native import (
    DeterministicLocalProvider,
    FinishReason,
    GarvisError,
    HttpProvider,
    HttpProviderConfig,
    HttpResponse,
    ImagePart,
    InvalidRequestError,
    Message,
    ModelRequest,
    ModelResponse,
    Provider,
    RateLimitError,
    ResponseCompleted,
    ResponseStarted,
    Role,
    StreamErrorEvent,
    StreamEvent,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallCompleted,
    ToolCallDelta,
    ToolChoice,
    ToolDefinition,
    ToolResult,
    Usage,
    UsageEvent,
    make_id,
    stream_event_from_dict,
    stream_event_to_dict,
)
from garvis_native.providers import events_to_ndjson
from garvis_native.runner import Agent, BodyRequest, BodyResponse, NativeRunner
from garvis_native.types import (
    AuthenticationError,
    PermissionDeniedError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


def sample_request(**overrides: Any) -> ModelRequest:
    kwargs: dict[str, Any] = {
        "model": "garvis-echo-1",
        "messages": (
            Message.system("be exact"),
            Message.user("hello garvis"),
        ),
        "tools": (
            ToolDefinition(
                name="lookup",
                description="look something up",
                parameters={"type": "object", "properties": {}},
            ),
        ),
    }
    kwargs.update(overrides)
    return ModelRequest(**kwargs)


class TestIdsAndMessages(unittest.TestCase):
    def test_make_id_unique_and_prefixed(self):
        ids = {make_id("resp") for _ in range(200)}
        self.assertEqual(len(ids), 200)
        self.assertTrue(all(i.startswith("resp_") for i in ids))

    def test_make_id_rejects_bad_prefix(self):
        for bad in ("", "1abc", "Has Space", "x" * 40):
            with self.assertRaises(InvalidRequestError):
                make_id(bad)

    def test_message_constructors_and_text(self):
        self.assertEqual(Message.system("s").role, Role.SYSTEM)
        self.assertEqual(Message.user("u").text, "u")
        msg = Message(
            role=cast(Role, "user"),  # str coerced to Role
            content=(TextPart("a"), ImagePart(url="https://x.test/i.png"),
                     TextPart("b")),
        )
        self.assertEqual(msg.text, "ab")
        self.assertIs(msg.role, Role.USER)

    def test_message_invariants(self):
        with self.assertRaises(InvalidRequestError):  # empty
            Message(role=Role.USER)
        with self.assertRaises(InvalidRequestError):  # tool_calls on user
            Message.user("hi").__class__(
                role=Role.USER,
                content=(TextPart("hi"),),
                tool_calls=(ToolCall(name="lookup"),),
            )
        with self.assertRaises(InvalidRequestError):  # tool w/o call id
            Message(role=Role.TOOL, content=(TextPart("r"),))
        with self.assertRaises(InvalidRequestError):  # call id on user
            Message(role=Role.USER, content=(TextPart("r"),),
                    tool_call_id="call_1")
        with self.assertRaises(InvalidRequestError):  # unknown role
            Message(role=cast(Role, "narrator"), content=(TextPart("r"),))

    def test_image_part_exactly_one_source(self):
        with self.assertRaises(InvalidRequestError):
            ImagePart()
        with self.assertRaises(InvalidRequestError):
            ImagePart(url="https://x.test/i.png", data_base64="AAAA")
        with self.assertRaises(InvalidRequestError):
            ImagePart(url="ftp://x.test/i.png")
        self.assertEqual(ImagePart(data_base64="AAAA").media_type, "image/png")

    def test_message_roundtrip_with_tool_calls(self):
        msg = Message.assistant(
            "checking",
            tool_calls=(ToolCall(name="lookup", arguments={"q": "phi"}),),
        )
        clone = Message.from_dict(json.loads(json.dumps(msg.to_dict())))
        self.assertEqual(clone, msg)

    def test_tool_result_message_roundtrip(self):
        result = ToolResult.text("call_1", "found it", name="lookup")
        msg = Message.tool(result)
        self.assertEqual(msg.role, Role.TOOL)
        self.assertEqual(msg.tool_call_id, "call_1")
        self.assertEqual(Message.from_dict(msg.to_dict()), msg)
        self.assertEqual(ToolResult.from_dict(result.to_dict()), result)


class TestTools(unittest.TestCase):
    def test_tool_definition_validation_and_roundtrip(self):
        tool = ToolDefinition(name="a-b_c9", description="d",
                              parameters={"type": "object"}, strict=True)
        self.assertEqual(ToolDefinition.from_dict(tool.to_dict()), tool)
        for bad in ("", "has space", "x" * 65, "dot.name"):
            with self.assertRaises(InvalidRequestError):
                ToolDefinition(name=bad)
        with self.assertRaises(InvalidRequestError):  # non-JSON params
            ToolDefinition(name="ok", parameters={"f": object()})

    def test_tool_call_arguments_json(self):
        call = ToolCall.from_arguments_json("lookup", '{"q": 1}', id="call_x")
        self.assertEqual(call.arguments, {"q": 1})
        self.assertEqual(json.loads(call.arguments_json), {"q": 1})
        self.assertEqual(ToolCall.from_dict(call.to_dict()), call)
        with self.assertRaises(InvalidRequestError):
            ToolCall.from_arguments_json("lookup", "not json")
        with self.assertRaises(InvalidRequestError):
            ToolCall.from_arguments_json("lookup", "[1, 2]")

    def test_tool_result_error_flag(self):
        result = ToolResult.text("call_1", "boom", is_error=True)
        self.assertTrue(result.is_error)
        self.assertEqual(result.text_content, "boom")


class TestUsageRequestResponse(unittest.TestCase):
    def test_usage_totals_and_addition(self):
        usage = Usage(input_tokens=10, output_tokens=5, cached_input_tokens=4)
        self.assertEqual(usage.total_tokens, 15)
        self.assertEqual((usage + Usage(1, 2)).total_tokens, 18)
        self.assertEqual(Usage.from_dict(usage.to_dict()), usage)
        with self.assertRaises(InvalidRequestError):  # total mismatch
            Usage(input_tokens=1, output_tokens=1, total_tokens=99)
        with self.assertRaises(InvalidRequestError):  # bool is not a count
            Usage(input_tokens=True)
        with self.assertRaises(InvalidRequestError):  # cached > input
            Usage(input_tokens=1, cached_input_tokens=2)
        with self.assertRaises(InvalidRequestError):  # negative
            Usage(output_tokens=-1)

    def test_request_roundtrip(self):
        request = sample_request(
            tool_choice="lookup", temperature=0.5, max_output_tokens=64,
            stream=True, metadata={"beat": 7},
        )
        clone = ModelRequest.from_dict(
            json.loads(json.dumps(request.to_dict()))
        )
        self.assertEqual(clone, request)
        self.assertEqual(request.last_user_text, "hello garvis")

    def test_request_validation(self):
        with self.assertRaises(InvalidRequestError):  # no messages
            ModelRequest(model="m", messages=())
        with self.assertRaises(InvalidRequestError):  # duplicate tools
            sample_request(tools=(ToolDefinition("a"), ToolDefinition("a")))
        with self.assertRaises(InvalidRequestError):  # forced unknown tool
            sample_request(tool_choice="missing")
        with self.assertRaises(InvalidRequestError):  # required, no tools
            sample_request(tools=(), tool_choice=ToolChoice.REQUIRED)
        with self.assertRaises(InvalidRequestError):  # temperature range
            sample_request(temperature=2.5)
        with self.assertRaises(InvalidRequestError):  # max tokens
            sample_request(max_output_tokens=0)
        # string form of a standard choice is accepted and normalized
        self.assertIs(sample_request(tool_choice="none").tool_choice,
                      ToolChoice.NONE)

    def test_response_roundtrip_and_tool_finish(self):
        response = ModelResponse(
            model="garvis-echo-1",
            message=Message.assistant(
                tool_calls=(ToolCall(name="lookup"),)
            ),
            usage=Usage(3, 2),
            created_at=123,
        )
        # tool calls with default STOP are corrected to TOOL_CALLS
        self.assertIs(response.finish_reason, FinishReason.TOOL_CALLS)
        self.assertEqual([c.name for c in response.tool_calls], ["lookup"])
        clone = ModelResponse.from_dict(
            json.loads(json.dumps(response.to_dict()))
        )
        self.assertEqual(clone, response)

    def test_response_requires_assistant_message(self):
        with self.assertRaises(InvalidRequestError):
            ModelResponse(model="m", message=Message.user("hi"))

    def test_from_dict_rejects_unknown_fields(self):
        payload = sample_request().to_dict()
        payload["surprise"] = 1
        with self.assertRaises(InvalidRequestError):
            ModelRequest.from_dict(payload)
        with self.assertRaises(InvalidRequestError):
            Message.from_dict({"role": "user", "content": [
                {"type": "hologram", "text": "x"}]})


class TestStreamEventsAndErrors(unittest.TestCase):
    def test_every_event_roundtrips(self):
        response = ModelResponse(
            model="m", message=Message.assistant("hi"),
            usage=Usage(1, 1), created_at=5,
        )
        events: list[StreamEvent] = [
            ResponseStarted(response_id=response.id, model="m"),
            TextDelta(delta="h", response_id=response.id),
            ToolCallDelta(tool_call_id="call_1", name="lookup",
                          arguments_delta='{"q"'),
            ToolCallCompleted(tool_call=ToolCall(name="lookup")),
            UsageEvent(usage=Usage(1, 1)),
            ResponseCompleted(response=response),
            StreamErrorEvent(error=RateLimitError("slow down")),
        ]
        for event in events:
            clone = stream_event_from_dict(
                json.loads(json.dumps(stream_event_to_dict(event)))
            )
            self.assertEqual(type(clone), type(event))
            if not isinstance(event, StreamErrorEvent):
                self.assertEqual(clone, event)
        with self.assertRaises(InvalidRequestError):
            stream_event_from_dict({"type": "mystery"})
        with self.assertRaises(InvalidRequestError):
            stream_event_to_dict("not an event")  # type: ignore[arg-type]

    def test_error_hierarchy_and_roundtrip(self):
        err = RateLimitError("slow", details={"retry_after_seconds": 2.5})
        self.assertTrue(err.retryable)
        self.assertEqual(err.status_code, 429)
        self.assertEqual(err.retry_after_seconds, 2.5)
        clone = GarvisError.from_dict(err.to_dict())
        self.assertIsInstance(clone, RateLimitError)
        self.assertEqual(clone.code, "rate_limited")
        # validation errors double as ValueError for plain call-sites
        self.assertIsInstance(InvalidRequestError("x"), ValueError)
        self.assertFalse(AuthenticationError("x").retryable)


class TestDeterministicLocalProvider(unittest.TestCase):
    def test_echo_is_deterministic(self):
        provider = DeterministicLocalProvider()
        first = provider.complete(sample_request())
        second = DeterministicLocalProvider().complete(sample_request())
        self.assertEqual(first.output_text, "hello garvis")
        self.assertEqual(first.id, second.id)  # counter-based ids
        self.assertEqual(first.id, "resp_local_000001")
        self.assertIsInstance(provider, Provider)

    def test_scripted_queue_and_handler(self):
        provider = DeterministicLocalProvider(responses=("one", "two"))
        self.assertEqual(provider.complete(sample_request()).output_text, "one")
        self.assertEqual(provider.complete(sample_request()).output_text, "two")
        # queue exhausted -> falls back to echo
        self.assertEqual(
            provider.complete(sample_request()).output_text, "hello garvis"
        )
        handled = DeterministicLocalProvider(
            handler=lambda req: req.last_user_text.upper()
        )
        self.assertEqual(
            handled.complete(sample_request()).output_text, "HELLO GARVIS"
        )

    def test_forced_tool_choice_emits_call(self):
        provider = DeterministicLocalProvider()
        response = provider.complete(sample_request(tool_choice="lookup"))
        self.assertIs(response.finish_reason, FinishReason.TOOL_CALLS)
        self.assertEqual([c.name for c in response.tool_calls], ["lookup"])
        response = provider.complete(
            sample_request(tool_choice=ToolChoice.REQUIRED)
        )
        self.assertEqual([c.name for c in response.tool_calls], ["lookup"])

    def test_stream_reconstructs_text(self):
        provider = DeterministicLocalProvider(chunk_size=4)
        events = list(provider.stream(sample_request()))
        self.assertIsInstance(events[0], ResponseStarted)
        self.assertIsInstance(events[-1], ResponseCompleted)
        text = "".join(e.delta for e in events if isinstance(e, TextDelta))
        self.assertEqual(text, "hello garvis")
        self.assertTrue(any(isinstance(e, UsageEvent) for e in events))

    def test_native_model_compat_and_heartbeat(self):
        # respond() matches the existing slice's NativeModel shape...
        provider = DeterministicLocalProvider()
        compat = provider.respond(SimpleNamespace(
            instructions="be exact", input_text="  ping  ", tools=(),
        ))
        self.assertEqual(compat.output_text, "ping")
        self.assertEqual(compat.tool_calls, ())
        # ...so it drops into the heartbeat runner unchanged. Use the
        # shipped garvis_native.runner.NativeRunner (self-contained:
        # PR #201 uploads only the garvis_native package + these tests,
        # not the local native_kernel slice module, and an unrelated
        # native_kernel module may exist in the repo without
        # HeartbeatRunner). The adapter only translates the runner's
        # BodyRequest/BodyResponse to the provider's compat shape.
        class ProviderBody:
            name = provider.name

            def respond(self, request: BodyRequest) -> BodyResponse:
                compat_response = provider.respond(SimpleNamespace(
                    instructions=request.instructions,
                    input_text=request.input_text,
                    tools=request.tool_names,
                ))
                return BodyResponse(output_text=compat_response.output_text)

        runner = NativeRunner(
            [Agent(name="main", instructions="be exact", body=ProviderBody())],
            oab=(2.0, 2.0, 2.0),
            predictor=lambda turn, agent, text: "echo returns ping",
            verifier=lambda statement, output, tools: (
                "VERIFIED" if output == "ping" else "FAILED"
            ),
        )
        result = runner.run("main", "ping")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_output, "ping")
        beat = result.beats[0]
        self.assertEqual(beat.verdict, "VERIFIED")
        assert beat.c_value is not None
        self.assertAlmostEqual(beat.c_value, 4.0)  # diagonal C = k^2
        self.assertNotEqual(beat.r_after, beat.r_before)


class FakeTransport:
    """Records requests; replays queued responses or raises."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def ok_response(text="hosted hello") -> HttpResponse:
    payload = ModelResponse(
        model="hosted-1",
        message=Message.assistant(text),
        usage=Usage(4, 2),
        created_at=99,
    ).to_dict()
    return HttpResponse(
        status=200,
        headers={"Content-Type": "application/json"},
        body=json.dumps(payload).encode(),
    )


def http_provider(transport, **config_overrides: Any) -> HttpProvider:
    config_kwargs: dict[str, Any] = {
        "base_url": "https://body.example.test/root/",
        "model": "hosted-1",
        "api_key_env": "GARVIS_TEST_KEY",
        "timeout_seconds": 5,
    }
    config_kwargs.update(config_overrides)
    return HttpProvider(
        HttpProviderConfig(**config_kwargs),
        transport=transport,
        environ={"GARVIS_TEST_KEY": "test-key-value"},
    )


class TestHttpProviderConfig(unittest.TestCase):
    def test_valid_config_normalizes(self):
        config = HttpProviderConfig(
            base_url="https://body.example.test/root/",
            model="hosted-1",
            api_key_env="SOME_KEY",
        )
        self.assertEqual(config.url, "https://body.example.test/root/generate")
        self.assertNotIn("test-key", repr(config))  # env name only

    def test_config_validation(self):
        bad: list[dict[str, Any]] = [
            {"base_url": "not-a-url", "model": "m"},
            {"base_url": "ftp://x.test", "model": "m"},
            {"base_url": "https://user:pass@x.test", "model": "m"},
            {"base_url": "https://x.test/?q=1", "model": "m"},
            {"base_url": "https://x.test", "model": ""},
            {"base_url": "https://x.test", "model": "m", "api_key_env": "1BAD"},
            {"base_url": "https://x.test", "model": "m",
                 "api_key_env": "has space"},
            {"base_url": "https://x.test", "model": "m", "timeout_seconds": 0},
            {"base_url": "https://x.test", "model": "m", "timeout_seconds": 9999},
            {"base_url": "https://x.test", "model": "m", "path": "generate"},
            {"base_url": "https://x.test", "model": "m",
                 "extra_headers": {"Authorization": "Bearer x"}},
        ]
        for kwargs in bad:
            with self.assertRaises(InvalidRequestError, msg=str(kwargs)):
                HttpProviderConfig(**kwargs)


class TestHttpProvider(unittest.TestCase):
    def test_complete_sends_native_wire_format(self):
        transport = FakeTransport(ok_response())
        provider = http_provider(transport)
        response = provider.complete(sample_request(model="caller-asked"))
        self.assertEqual(response.output_text, "hosted hello")
        sent = transport.requests[0]
        self.assertEqual(sent.method, "POST")
        self.assertEqual(sent.url, "https://body.example.test/root/generate")
        self.assertEqual(sent.timeout_seconds, 5.0)
        self.assertEqual(sent.headers["Authorization"], "Bearer test-key-value")
        body = json.loads(sent.body)
        # config model is authoritative over the caller's model field
        self.assertEqual(body["model"], "hosted-1")
        self.assertEqual(body["messages"][1]["content"][0]["text"],
                         "hello garvis")
        self.assertFalse(body["stream"])

    def test_missing_env_key_fails_before_transport(self):
        transport = FakeTransport(ok_response())
        provider = HttpProvider(
            HttpProviderConfig(
                base_url="https://body.example.test",
                model="hosted-1",
                api_key_env="GARVIS_MISSING_KEY",
            ),
            transport=transport,
            environ={},
        )
        with self.assertRaises(AuthenticationError) as ctx:
            provider.complete(sample_request())
        self.assertIn("GARVIS_MISSING_KEY", str(ctx.exception))
        self.assertEqual(transport.requests, [])

    def test_no_key_configured_sends_no_auth_header(self):
        transport = FakeTransport(ok_response())
        provider = http_provider(transport, api_key_env=None)
        provider.complete(sample_request())
        self.assertNotIn("Authorization", transport.requests[0].headers)

    def test_error_status_mapping(self):
        cases = [
            (400, InvalidRequestError),
            (401, AuthenticationError),
            (403, PermissionDeniedError),
            (404, InvalidRequestError),
            (408, ProviderTimeoutError),
            (422, InvalidRequestError),
            (500, ProviderUnavailableError),
            (503, ProviderUnavailableError),
            (504, ProviderTimeoutError),
            (418, ProviderResponseError),
        ]
        for status, error_type in cases:
            body = json.dumps(
                {"error": {"message": f"status {status} happened"}}
            ).encode()
            provider = http_provider(
                FakeTransport(HttpResponse(status=status, body=body))
            )
            with self.assertRaises(error_type, msg=f"status {status}") as ctx:
                provider.complete(sample_request())
            self.assertEqual(ctx.exception.status_code, status)
            self.assertIn(str(status), ctx.exception.message)

    def test_rate_limit_retry_after(self):
        provider = http_provider(FakeTransport(HttpResponse(
            status=429,
            headers={"Retry-After": "3"},
            body=b'{"error": {"message": "slow down"}}',
        )))
        with self.assertRaises(RateLimitError) as ctx:
            provider.complete(sample_request())
        self.assertTrue(ctx.exception.retryable)
        self.assertEqual(ctx.exception.retry_after_seconds, 3.0)

    def test_malformed_success_bodies(self):
        for body in (b"not json", b'{"model": 1}', b"[1,2]"):
            provider = http_provider(
                FakeTransport(HttpResponse(status=200, body=body))
            )
            with self.assertRaises(ProviderResponseError, msg=str(body)):
                provider.complete(sample_request())

    def test_transport_failures_map_to_typed_errors(self):
        provider = http_provider(FakeTransport(TimeoutError("slow")))
        with self.assertRaises(ProviderTimeoutError):
            provider.complete(sample_request())
        provider = http_provider(FakeTransport(OSError("refused")))
        with self.assertRaises(ProviderUnavailableError):
            provider.complete(sample_request())

    def test_stream_ndjson_roundtrip(self):
        local = DeterministicLocalProvider(chunk_size=5)
        ndjson = events_to_ndjson(local.stream(sample_request()))
        transport = FakeTransport(HttpResponse(status=200, body=ndjson))
        provider = http_provider(transport)
        events = list(provider.stream(sample_request()))
        text = "".join(e.delta for e in events if isinstance(e, TextDelta))
        self.assertEqual(text, "hello garvis")
        self.assertIsInstance(events[-1], ResponseCompleted)
        self.assertTrue(json.loads(transport.requests[0].body)["stream"])

    def test_stream_error_status_and_bad_line(self):
        provider = http_provider(FakeTransport(
            HttpResponse(status=503, body=b"down")
        ))
        with self.assertRaises(ProviderUnavailableError):
            list(provider.stream(sample_request()))
        provider = http_provider(FakeTransport(
            HttpResponse(status=200, body=b'{"type": "mystery"}\n')
        ))
        with self.assertRaises(ProviderResponseError):
            list(provider.stream(sample_request()))

    def test_respond_compat_over_http(self):
        provider = http_provider(FakeTransport(ok_response("pong")))
        compat = provider.respond(SimpleNamespace(
            instructions="", input_text="ping", tools=("lookup",),
        ))
        self.assertEqual(compat.output_text, "pong")
        self.assertEqual(compat.usage_tokens, 6)


def vendor_import_offenders(root):
    vendors = {"openai", "anthropic", "agents"}
    offenders = []
    for path in sorted(pathlib.Path(root).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            for name in names:
                if name in vendors:
                    offenders.append(f"{path}: {name}")
    return sorted(offenders)


class TestNoVendorImports(unittest.TestCase):
    def test_package_has_zero_vendor_imports(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        package_dir = root / "src" / "garvis_native"
        files = sorted(package_dir.rglob("*.py"))
        self.assertGreater(len(files), 0, "vendor scan is vacuous")
        self.assertEqual(vendor_import_offenders(package_dir), [])

    def test_planted_vendor_import_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            planted = pathlib.Path(tmp) / "planted.py"
            planted.write_text("import openai" + chr(10), encoding="utf-8")
            clean = pathlib.Path(tmp) / "clean.py"
            clean.write_text("import json" + chr(10), encoding="utf-8")
            offenders = vendor_import_offenders(tmp)
            self.assertEqual(len(offenders), 1)
            self.assertIn("openai", offenders[0])


if __name__ == "__main__":
    unittest.main()
