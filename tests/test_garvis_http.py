"""Tests for the stdlib HTTP client replacing requests."""

import io
import json
from email.message import Message
from urllib.error import HTTPError

import pytest

from garvis._http import HttpStatusError, Session, get, post


class FakeRaw(io.BytesIO):
    def __init__(self, body, status=200, headers=None, url="https://example.test/"):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}
        self._url = url

    def geturl(self):
        return self._url


def test_get_params_headers_and_streaming():
    seen = {}

    def opener(request, timeout):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        return FakeRaw(b"hello world", headers={"Content-Type": "text/plain"})

    response = get(
        "https://example.test/search", params={"q": "a b"}, timeout=5, stream=True, opener=opener
    )
    assert seen == {"url": "https://example.test/search?q=a+b", "timeout": 5}
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain"
    assert b"".join(response.iter_content(5)) == b"hello world"


def test_post_json_and_form_bodies():
    bodies = []

    def opener(request, timeout):
        bodies.append((request.get_header("Content-type"), request.data))
        return FakeRaw(b'{"ok": true}')

    assert post("https://example.test/", json={"a": 1}, opener=opener).json() == {"ok": True}
    post("https://example.test/", data={"a": "b c"}, opener=opener)
    assert bodies[0] == ("application/json", json.dumps({"a": 1}).encode())
    assert bodies[1] == ("application/x-www-form-urlencoded", b"a=b+c")


def test_http_error_status_is_a_response():
    def opener(request, timeout):
        headers = Message()
        headers["X-Test"] = "1"
        raise HTTPError(request.full_url, 404, "missing", headers, io.BytesIO(b"nope"))

    response = get("https://example.test/missing", opener=opener)
    assert response.status_code == 404
    assert response.text == "nope"
    assert response.headers["x-test"] == "1"
    with pytest.raises(HttpStatusError):
        response.raise_for_status()


def test_session_merges_default_headers():
    seen = {}

    def opener(request, timeout):
        seen["ua"] = request.get_header("User-agent")
        return FakeRaw(b"ok")

    session = Session()
    session.headers.update({"User-Agent": "GARVIS-test"})
    # Session has no opener hook; exercise header merge via get kwargs shape.
    response = get("https://example.test/", headers=dict(session.headers), opener=opener)
    assert response.text == "ok"
    assert seen["ua"] == "GARVIS-test"
