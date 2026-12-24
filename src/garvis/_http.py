"""Small stdlib HTTP client replacing the requests dependency.

Only the surface GARVIS callers need is provided: get/post with query
params, form or JSON bodies, headers, timeouts, optional streaming
reads, and a response with status_code, headers, url, text/content,
json(), iter_content() and raise_for_status(). HTTP error statuses
are returned as responses (like requests); network failures raise
OSError subclasses, and raise_for_status raises HttpStatusError
(also an OSError).
"""

from __future__ import annotations

import json as _json
from collections.abc import Callable, Iterable, Mapping
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

__all__ = ["HttpResponse", "HttpStatusError", "Session", "get", "post", "request"]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HttpStatusError(OSError):
    """Raised by HttpResponse.raise_for_status for 4xx/5xx."""

    def __init__(self, status_code: int, url: str) -> None:
        super().__init__(f"HTTP {status_code} for {url}")
        self.status_code = status_code
        self.url = url


class HttpResponse:
    def __init__(
        self,
        status_code: int,
        body: bytes = b"",
        headers: Mapping[str, str] | None = None,
        url: str = "",
        stream: Any = None,
    ) -> None:
        self.status_code = status_code
        self._body = body
        # Header names are case-insensitive; store them lower-cased.
        self.headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        self.url = url
        self._stream = stream

    @property
    def content(self) -> bytes:
        if self._stream is not None:
            self._body = self._stream.read()
            self.close()
        return self._body

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    @property
    def ok(self) -> bool:
        return self.status_code < 400

    def json(self) -> Any:
        return _json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise HttpStatusError(self.status_code, self.url)

    def iter_content(self, chunk_size: int = 8192) -> Iterable[bytes]:
        if self._stream is None:
            for start in range(0, len(self._body), chunk_size):
                yield self._body[start : start + chunk_size]
            return
        while True:
            chunk = self._stream.read(chunk_size)
            if not chunk:
                break
            yield chunk

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            finally:
                self._stream = None

    def __enter__(self) -> HttpResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def request(
    method: str,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    json: Any = None,
    data: Mapping[str, Any] | bytes | str | None = None,
    timeout: float = 30,
    stream: bool = False,
    allow_redirects: bool = True,
    opener: Callable[..., Any] | None = None,
) -> HttpResponse:
    if params:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}{urlencode(params, doseq=True)}"
    request_headers = dict(headers or {})
    body: bytes | None = None
    if json is not None:
        body = _json.dumps(json).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
    elif data is not None:
        if isinstance(data, Mapping):
            body = urlencode(data, doseq=True).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
        elif isinstance(data, str):
            body = data.encode("utf-8")
        else:
            body = bytes(data)
    raw_request = Request(url, data=body, headers=request_headers, method=method)
    if opener is not None:
        open_url = opener
    elif allow_redirects:
        open_url = urlopen
    else:
        open_url = build_opener(_NoRedirect).open
    try:
        raw = open_url(raw_request, timeout=timeout)
    except HTTPError as exc:
        # Like requests, an HTTP error status is a response, not a raise.
        raw = exc
    status = int(getattr(raw, "status", None) or getattr(raw, "code", 0) or 0)
    raw_headers = getattr(raw, "headers", None)
    header_items = raw_headers.items() if raw_headers is not None else []
    final_url = raw.geturl() if hasattr(raw, "geturl") else url
    if stream:
        return HttpResponse(status, b"", dict(header_items), final_url, stream=raw)
    try:
        payload = raw.read()
    finally:
        raw.close()
    return HttpResponse(status, payload, dict(header_items), final_url)


def get(url: str, **kwargs: Any) -> HttpResponse:
    return request("GET", url, **kwargs)


def post(url: str, **kwargs: Any) -> HttpResponse:
    return request("POST", url, **kwargs)


class Session:
    """Minimal session: default headers plus get/post."""

    def __init__(self) -> None:
        self.headers: dict[str, str] = {}

    def get(self, url: str, **kwargs: Any) -> HttpResponse:
        kwargs["headers"] = {**self.headers, **(kwargs.get("headers") or {})}
        return get(url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> HttpResponse:
        kwargs["headers"] = {**self.headers, **(kwargs.get("headers") or {})}
        return post(url, **kwargs)

    def close(self) -> None:
        return None
