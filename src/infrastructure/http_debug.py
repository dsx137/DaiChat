from __future__ import annotations

import contextvars
import functools
import json
import re
import threading
from typing import Final

import httpx
from pydantic import TypeAdapter

from src.core.turns import JsonValue
from src.infrastructure.config import DATA_DIRECTORY


_VERBOSE = contextvars.ContextVar("daichat_http_verbose", default=False)
_REDACTED: Final = "[REDACTED]"
_SECRET: Final = {"apikey", "accesstoken", "refreshtoken", "clientsecret", "password", "signature", "sig", "token", "key", "authorization", "cookie", "credential", "credentials", "secret"}
_DATA: Final = re.compile(r"^data:[^;,]+;base64,", re.IGNORECASE)
DEBUG_PATH: Final = DATA_DIRECTORY / "debug.log"
_WRITE_LOCK: Final = threading.Lock()
_JSON_VALUE_ADAPTER: Final = TypeAdapter(JsonValue)


def write(text: str) -> None:
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK, DEBUG_PATH.open("a", encoding="utf-8") as log:
        log.write(text.rstrip("\n") + "\n")


def _key(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _body(request: httpx.Request) -> JsonValue:
    content_type = request.headers.get("content-type", "").partition(";")[0]
    if content_type != "application/json" and not content_type.endswith("+json"):
        return "[NON-JSON BODY OMITTED]"
    try:
        content = request.content
    except httpx.RequestNotRead:
        return "[BODY NOT BUFFERED]"
    if not content:
        return "[EMPTY BODY]"
    try:
        return _redact(_JSON_VALUE_ADAPTER.validate_json(content))
    except ValueError:
        return "[INVALID JSON BODY OMITTED]"


def _redact(value: JsonValue, path: tuple[str, ...] = ()) -> JsonValue:
    match value:
        case dict() as mapping:
            return {
                str(key): _REDACTED if _key(str(key)) in _SECRET else _redact(child, (*path, _key(str(key))))
                for key, child in mapping.items()
            }
        case list() as values:
            return [_redact(item, path) for item in values]
        case str() as text:
            binary = len(path) >= 2 and path[-1] == "data" and path[-2] in {"inlinedata", "blob"}
            return f"[BASE64 REDACTED: {len(text)} chars]" if len(text) >= 256 and (binary or _DATA.match(text)) else text
        case _:
            return value


def _write_request(request: httpx.Request) -> None:
    url = request.url.copy_with(username=None, password=None)
    query = [(key, _REDACTED if _key(key) in _SECRET else value) for key, value in url.params.multi_items()]
    payload = {
        "method": request.method,
        "url": str(url.copy_with(query=str(httpx.QueryParams(query)).encode("ascii"))),
        "headers": [[name.casefold(), _REDACTED if _key(name) in _SECRET else value] for name, value in request.headers.multi_items()],
        "body": _body(request),
    }
    write("[HTTPX] " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def install_http_debug() -> None:
    # Monkey-patch httpx.Client and AsyncClient._send_single_request once at startup.
    # The patch is idempotent: the original is saved to _daichat_original_send so re-import is safe.
    if not hasattr(httpx.Client, "_daichat_original_send"):
        original_sync = httpx.Client._send_single_request

        @functools.wraps(original_sync)
        def send_sync(client: httpx.Client, request: httpx.Request) -> httpx.Response:
            if is_verbose():
                _write_request(request)
            return original_sync(client, request)

        httpx.Client._daichat_original_send = original_sync
        httpx.Client._send_single_request = send_sync
    if not hasattr(httpx.AsyncClient, "_daichat_original_send"):
        original_async = httpx.AsyncClient._send_single_request

        @functools.wraps(original_async)
        async def send_async(client: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
            if is_verbose():
                _write_request(request)
            return await original_async(client, request)

        httpx.AsyncClient._daichat_original_send = original_async
        httpx.AsyncClient._send_single_request = send_async


def set_verbose(enabled: bool) -> None:
    _VERBOSE.set(enabled)


def toggle_verbose() -> bool:
    enabled = not _VERBOSE.get()
    _VERBOSE.set(enabled)
    return enabled


def is_verbose() -> bool:
    return _VERBOSE.get()
