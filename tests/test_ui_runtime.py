from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anyio
from chainlit.input_widget import Select
from google.genai.errors import ServerError, UnknownApiResponseError
from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelResponse,
    ModelRetry,
    RunContext,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from src.core.turns import ModReference
from src.infrastructure.config import (
    AppConfig,
    PlatformConfig,
    SessionSettings,
    StageSettings,
)
from src.infrastructure.runtime import (
    _close_stage_agents,
    build_runtime,
    build_stage_agents,
    drop_backend_mod,
    load_backend_mod,
    model_for,
)
from src.infrastructure.mods import BackendEntry, ModCatalog, ModPart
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
    thread = threading.Thread(target=server.serve_forever)
    thread.start()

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

    try:
        return anyio.run(stream)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


class RuntimeConfigurationTests(unittest.TestCase):
    def test_gemini_stream_ignores_sse_keepalive_comments(self) -> None:
        payload = json.dumps(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "hello"}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        ).encode()

        self.assertEqual(_stream_gemini(b"data: " + payload + b"\n\n"), "hello")
        self.assertEqual(
            _stream_gemini(b": keep-alive\n\ndata: " + payload + b"\n\n"),
            "hello",
        )

    def test_gemini_stream_keeps_malformed_json_and_http_errors_visible(self) -> None:
        with self.assertRaises(UnknownApiResponseError):
            _stream_gemini(b"data: {not-json}\n\n")
        with self.assertRaises(ServerError):
            _stream_gemini(b'{"error":{"message":"upstream failed"}}', status=500)

    def test_missing_frontend_credentials_do_not_allocate_runtime(self) -> None:
        config = AppConfig(platforms={"frontend": PlatformConfig(channel="openai")})
        settings = SessionSettings(frontend=StageSettings(platform="frontend", model="model"))

        runtime, catalog = build_runtime(config, settings)

        self.assertIsNone(runtime)
        self.assertEqual(catalog.entries, ())

    def test_ui_values_build_nested_stage_settings(self) -> None:
        config = AppConfig(
            platforms={"frontend": PlatformConfig(api_key="test", models=["model"])}
        )
        settings = session_settings(
            config,
            {
                "nickname": "Tester",
                "frontend_platform": "frontend",
                "frontend_model": "model",
                "frontend_streaming": False,
                "backend_agents_enabled": False,
            },
        )

        self.assertEqual(settings.nickname, "Tester")
        self.assertFalse(settings.frontend.streaming)
        self.assertEqual(settings.frontend.platform, "frontend")
        self.assertEqual(settings.frontend.model, "model")
        self.assertFalse(settings.backend_agents_enabled)

    def test_unconfigured_select_placeholders_do_not_create_settings(self) -> None:
        config = AppConfig()
        inputs = {
            widget.id: widget
            for tab in settings_tabs(config)
            for widget in tab.inputs
            if isinstance(widget, Select)
        }

        self.assertTrue(inputs)
        self.assertTrue(all(value for widget in inputs.values() for value in widget.values))
        settings = session_settings(
            config,
            {
                "frontend_platform": inputs["frontend_platform"].values[0],
                "frontend_model": inputs["frontend_model"].values[0],
                "backend_platform": inputs["backend_platform"].values[0],
                "backend_model": inputs["backend_model"].values[0],
            },
        )

        self.assertEqual(settings.frontend.platform, "")
        self.assertIsNone(settings.frontend.model)
        self.assertEqual(settings.backend.platform, "")
        self.assertIsNone(settings.backend.model)

    def test_session_uses_current_runtime_constructor(self) -> None:
        config = AppConfig(
            platforms={"frontend": PlatformConfig(api_key="test", models=["model"])}
        )
        settings = SessionSettings(
            frontend=StageSettings(platform="frontend", model="model"),
            backend_agents_enabled=False,
        )

        session = _session_for(config, settings)
        try:
            self.assertIsNotNone(session.runtime)
            self.assertEqual(session.nickname, "Assistant")
            self.assertFalse(session.runtime.backend_agents_enabled)
            self.assertFalse(hasattr(session.runtime, "backend_catalog"))
            self.assertEqual(session._backend_context.catalog.entries, ())
            self.assertIsNone(session.runtime.stage_agents.assembler)
            self.assertIsNone(session.runtime.stage_agents.scriber)
        finally:
            anyio.run(session.aclose)

    def test_backend_toggle_controls_backend_stage_construction(self) -> None:
        config = AppConfig(
            platforms={
                "frontend": PlatformConfig(api_key="frontend-key", models=["frontend-model"]),
                "backend": PlatformConfig(api_key="backend-key", models=["backend-model"]),
            }
        )
        disabled = SessionSettings(
            frontend=StageSettings(platform="frontend", model="frontend-model"),
            backend=StageSettings(platform="backend", model="backend-model"),
            backend_agents_enabled=False,
        )
        enabled = disabled.model_copy(update={"backend_agents_enabled": True})

        disabled_runtime, disabled_catalog = build_runtime(config, disabled)
        enabled_runtime, enabled_catalog = build_runtime(config, enabled)
        self.assertIsNotNone(disabled_runtime)
        self.assertIsNotNone(enabled_runtime)
        assert disabled_runtime is not None
        assert enabled_runtime is not None
        try:
            self.assertEqual(disabled_catalog.entries, ())
            self.assertIsNone(disabled_runtime.stage_agents.assembler)
            self.assertIsNone(disabled_runtime.stage_agents.scriber)
            self.assertIsNone(disabled_runtime.stage_agents.compactor)
            self.assertIsNotNone(enabled_catalog)
            self.assertIsNotNone(enabled_runtime.stage_agents.assembler)
            self.assertIsNotNone(enabled_runtime.stage_agents.scriber)
            self.assertIsNotNone(enabled_runtime.stage_agents.compactor)
        finally:
            anyio.run(disabled_runtime.aclose)
            anyio.run(enabled_runtime.aclose)


class RuntimeInstructionTests(unittest.TestCase):
    def test_only_assembler_can_mutate_loaded_backend_mods(self) -> None:
        platform = PlatformConfig(channel="openai", api_key="test")
        stages = build_stage_agents(
            frontend_platform=platform,
            frontend_model_name="frontend-model",
            backend_platform=platform,
            backend_model_name="backend-model",
        )

        try:
            self.assertIsNotNone(stages.assembler)
            self.assertIsNotNone(stages.scriber)
            assert stages.assembler is not None
            assert stages.scriber is not None
            self.assertIs(stages.assembler._deps_type, ModCatalog)
            self.assertEqual(
                set(stages.assembler._function_toolset.tools),
                {"load_backend_mod", "drop_backend_mod"},
            )
            self.assertEqual(stages.chatter._function_toolset.tools, {})
            self.assertEqual(stages.scriber._function_toolset.tools, {})
        finally:
            anyio.run(_close_stage_agents, stages)

    def test_tools_retry_hidden_descendants_without_mutating_catalog(self) -> None:
        catalog = ModCatalog(
            (BackendEntry("Root", "Root", "Root description"),),
            {
                "Root": ModPart(
                    name="Root",
                    desc="Root description",
                    details=(
                        ModPart(
                            name="Child",
                            desc="Child description",
                            details=(
                                ModPart(
                                    name="Grandchild",
                                    desc="Grandchild description",
                                    info="hidden info",
                                ),
                            ),
                        ),
                    ),
                )
            },
        )
        before_references = catalog.loaded_references
        before_tree = catalog.to_tree()
        context = RunContext(deps=catalog, model=TestModel(), usage=RunUsage())

        self.assertIs(context.deps, catalog)
        for tool in (load_backend_mod, drop_backend_mod):
            for path in (("Child", "probe"), ("Child", "missing")):
                with self.assertRaises(ModelRetry) as raised:
                    tool(context, "Root", path)
                self.assertEqual(
                    str(raised.exception),
                    f"Cannot access backend mod Root:{path!r}: parent section is not loaded",
                )
                self.assertNotIn("Grandchild", str(raised.exception))

        self.assertEqual(catalog.loaded_references, before_references)
        self.assertEqual(catalog.to_tree(), before_tree)

    def test_model_tools_accept_literal_path_arrays(self) -> None:
        catalog = ModCatalog(
            (BackendEntry("Root", "Root", "Root description"),),
            {
                "Root": ModPart(
                    name="Root",
                    desc="Root description",
                    details=(
                        ModPart(name="A/B", desc="Slash description", info="slash info"),
                        ModPart(name="007", desc="Number description", info="number info"),
                    ),
                )
            },
        )
        schemas = {}
        requests = 0

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal requests
            requests += 1
            schemas.update(
                {
                    tool.name: tool.parameters_json_schema
                    for tool in info.function_tools
                }
            )
            match requests:
                case 1:
                    return ModelResponse(
                        parts=[ToolCallPart("load_backend_mod", {"backend_id": "Root", "path": ["A/B"]})]
                    )
                case 2:
                    self.assertEqual(
                        catalog.loaded_references,
                        (ModReference("Root"), ModReference("Root", ("A/B",))),
                    )
                    return ModelResponse(
                        parts=[ToolCallPart("drop_backend_mod", {"backend_id": "Root", "path": ["A/B"]})]
                    )
                case 3:
                    self.assertEqual(catalog.loaded_references, (ModReference("Root"),))
                    return ModelResponse(
                        parts=[ToolCallPart("load_backend_mod", {"backend_id": "Root", "path": ["007"]})]
                    )
                case 4:
                    self.assertEqual(
                        catalog.loaded_references,
                        (ModReference("Root"), ModReference("Root", ("007",))),
                    )
                    return ModelResponse(
                        parts=[ToolCallPart("drop_backend_mod", {"backend_id": "Root", "path": ["007"]})]
                    )
                case 5:
                    self.assertEqual(catalog.loaded_references, (ModReference("Root"),))
                    return ModelResponse(parts=[TextPart("done")])
                case unexpected:
                    raise AssertionError(f"Unexpected tool round: {unexpected}")

        result = Agent(
            FunctionModel(model),
            deps_type=ModCatalog,
            tools=(load_backend_mod, drop_backend_mod),
        ).run_sync("exercise literal paths", deps=catalog)

        self.assertEqual(result.output, "done")
        self.assertEqual(catalog.loaded_references, (ModReference("Root"),))
        for schema in schemas.values():
            self.assertEqual(schema["properties"]["path"]["type"], "array")
            self.assertEqual(schema["properties"]["path"]["items"], {"type": "string"})
