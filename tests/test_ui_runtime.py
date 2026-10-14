from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anyio
from chainlit.input_widget import Select
from google.genai.errors import ServerError, UnknownApiResponseError
from pydantic_ai import Agent
from pydantic_ai.models import DEFAULT_HTTP_TIMEOUT
from pydantic_ai.providers.google import GoogleProvider

from src.infrastructure.config import AppConfig, PlatformConfig, SessionSettings, StageSettings
from src.infrastructure.runtime import (
    _SseCommentTransport,
    _close_stage_agents,
    build_runtime,
    model_for,
)
from src.ui.handlers import _session_for
from src.ui.settings import session_settings, settings_tabs


def _stream_gemini(
    body: bytes,
    status: int = 200,
    base_path: str = "",
    request_paths: list[str] | None = None,
) -> str:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if request_paths is not None:
                request_paths.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    import threading

    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        async def stream() -> str:
            model = model_for(
                PlatformConfig(
                    channel="gemini",
                    api_key="test-key",
                    base_url=f"http://127.0.0.1:{server.server_port}{base_path}",
                ),
                "gemini-2.0-flash",
            )
            output = ""
            async with Agent(model) as agent, agent.run_stream("hello") as result:
                async for delta in result.stream_text(delta=True):
                    output += delta
            return output

        return anyio.run(stream)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


class RuntimeConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("src.ui.settings.FRONTEND_MODS_PATH", directory))
        self.enterContext(patch("src.infrastructure.runtime.FRONTEND_MODS_PATH", directory))

    def test_gemini_stream_ignores_sse_keepalive_comments(self) -> None:
        payload = json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}]}).encode()
        self.assertEqual(_stream_gemini(b": keep-alive\n\ndata: " + payload + b"\n\n"), "hello")

    def test_gemini_stream_keeps_malformed_json_and_http_errors_visible(self) -> None:
        with self.assertRaises(UnknownApiResponseError):
            _stream_gemini(b"data: {not-json}\n\n")
        with self.assertRaises(ServerError):
            _stream_gemini(b'{"error":{"message":"upstream failed"}}', status=500)

    def test_gemini_v1_base_url_uses_v1_endpoint_without_duplicate_segment(self) -> None:
        payload = json.dumps(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "hello"}],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        ).encode()
        for base_path in ("/go/v1", "/go/v1/"):
            request_paths: list[str] = []
            self.assertEqual(
                _stream_gemini(
                    b"data: " + payload + b"\n\n",
                    base_path=base_path,
                    request_paths=request_paths,
                ),
                "hello",
            )
            self.assertEqual(
                request_paths,
                ["/go/v1/models/gemini-2.0-flash:streamGenerateContent?alt=sse"],
            )

    def test_gemini_v1_normalization_is_limited_to_terminal_segment(self) -> None:
        cases = (
            ("http://example.test/go/v1", "http://example.test/go", "v1", True),
            ("http://example.test/go/v1/", "http://example.test/go", "v1", True),
            ("http://example.test/go", "http://example.test/go", "v1beta", False),
            (
                "http://example.test/go/v1/nested",
                "http://example.test/go/v1/nested",
                "v1beta",
                False,
            ),
            (
                "http://example.test/go?version=/v1",
                "http://example.test/go?version=/v1",
                "v1beta",
                False,
            ),
            ("http://example.test/v1beta", "http://example.test/v1beta", "v1beta", False),
            ("http://example.test/v10", "http://example.test/v10", "v1beta", False),
            (None, "https://generativelanguage.googleapis.com/", "v1beta", False),
        )
        for case in cases:
            with self.subTest(base_url=case[0]):
                base_url, expected_base_url, expected_api_version, matched = case
                model = model_for(
                    PlatformConfig(
                        channel="gemini",
                        api_key="test-key",
                        base_url=base_url or "",
                    ),
                    "gemini-2.0-flash",
                )
                provider = model.provider
                self.assertIsInstance(provider, GoogleProvider)
                http_client = provider.client._api_client._http_options.httpx_async_client

                async def close_provider() -> None:
                    async with provider:
                        pass
                    await provider.client.aio.aclose()
                    provider.client.close()

                try:
                    options = provider.client._api_client._http_options
                    self.assertEqual(str(options.base_url), expected_base_url)
                    self.assertEqual(options.api_version, expected_api_version)
                    if matched:
                        self.assertIs(http_client, provider._own_http_client)
                        self.assertIsNotNone(http_client)
                        assert http_client is not None
                        self.assertEqual(http_client.timeout.read, DEFAULT_HTTP_TIMEOUT)
                        self.assertIsInstance(http_client._transport, _SseCommentTransport)
                finally:
                    anyio.run(close_provider)
                if matched:
                    self.assertIsNotNone(http_client)
                    assert http_client is not None
                    self.assertTrue(http_client.is_closed)

    def test_non_gemini_base_url_is_unchanged(self) -> None:
        model = model_for(
            PlatformConfig(
                channel="openai",
                api_key="test-key",
                base_url="http://example.test/go/v1",
            ),
            "model",
        )

        async def close() -> None:
            await model.provider.client.close()

        try:
            self.assertEqual(str(model.provider.client.base_url), "http://example.test/go/v1/")
        finally:
            anyio.run(close)

    def test_missing_frontend_credentials_do_not_allocate_runtime(self) -> None:
        config = AppConfig(platforms={"frontend": PlatformConfig()})
        settings = SessionSettings(frontend=StageSettings(platform="frontend", model="model"))
        self.assertIsNone(build_runtime(config, settings))

    def test_settings_and_runtime_are_frontend_only(self) -> None:
        config = AppConfig(platforms={"frontend": PlatformConfig(api_key="test", models=["model"])})
        settings = session_settings(config, {"nickname": "Tester", "frontend_platform": "frontend", "frontend_model": "model", "frontend_streaming": False})
        self.assertEqual(settings.nickname, "Tester")
        self.assertFalse(settings.frontend.streaming)
        tabs = settings_tabs(config)
        self.assertEqual([tab.id for tab in tabs], ["frontend", "platform", "session"])
        self.assertFalse(any(widget.id.endswith("_mods") for tab in tabs for widget in tab.inputs))
        runtime = build_runtime(config, settings)
        self.assertIsNotNone(runtime)
        assert runtime is not None
        self.assertFalse(hasattr(runtime, "backend_agents_enabled"))
        self.assertFalse(hasattr(runtime.stage_agents, "assembler"))
        anyio.run(runtime.aclose)

    def test_unconfigured_select_placeholders_do_not_create_settings(self) -> None:
        config = AppConfig()
        inputs = {widget.id: widget for tab in settings_tabs(config) for widget in tab.inputs if isinstance(widget, Select)}
        settings = session_settings(config, {"frontend_platform": inputs["frontend_platform"].values[0], "frontend_model": inputs["frontend_model"].values[0]})
        self.assertEqual(settings.frontend.platform, "")
        self.assertIsNone(settings.frontend.model)

    def test_session_uses_frontend_runtime_constructor(self) -> None:
        config = AppConfig(platforms={"frontend": PlatformConfig(api_key="test", models=["model"])})
        settings = SessionSettings(frontend=StageSettings(platform="frontend", model="model"))
        session = _session_for(config, settings)
        try:
            self.assertIsNotNone(session.runtime)
            self.assertFalse(hasattr(session, "_backend_context"))
        finally:
            anyio.run(session.aclose)
