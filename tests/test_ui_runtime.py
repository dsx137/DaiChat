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

from src.infrastructure.config import AppConfig, PlatformConfig, SessionSettings, StageSettings
from src.infrastructure.runtime import _close_stage_agents, build_runtime, model_for
from src.ui.handlers import _session_for
from src.ui.settings import session_settings, settings_tabs


def _stream_gemini(body: bytes, status: int = 200) -> str:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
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
                    base_url=f"http://127.0.0.1:{server.server_port}",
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
