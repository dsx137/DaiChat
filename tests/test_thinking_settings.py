from __future__ import annotations

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import httpx
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from chainlit.input_widget import TextInput
from pydantic import ValidationError

from src.core.chat import ChatSession, ProviderError
from src.infrastructure.config import (
    AppConfig,
    PlatformConfig,
    SessionSettings,
    StageSettings,
    format_thinking,
    load_config,
    normalize_thinking,
    save_config,
)
from src.infrastructure.mods import ModCatalog
from src.infrastructure.runtime import (
    TurnRuntime,
    _close_stage_agents,
    _thinking_settings,
    build_stage_agents,
)
from src.ui import handlers
from src.ui.settings import session_settings, settings_tabs


class ThinkingSettingsTests(unittest.TestCase):
    def test_normalize_and_format_thinking_levels(self) -> None:
        self.assertEqual(normalize_thinking("None"), False)
        self.assertEqual(normalize_thinking("none"), False)
        self.assertIs(normalize_thinking("NONE"), False)
        self.assertIs(normalize_thinking(" nOnE "), False)
        self.assertEqual(normalize_thinking(None), False)
        self.assertEqual(normalize_thinking(""), False)
        self.assertEqual(normalize_thinking(False), False)
        self.assertEqual(normalize_thinking("false"), False)

        self.assertEqual(normalize_thinking(True), True)
        self.assertEqual(normalize_thinking("true"), True)
        self.assertEqual(normalize_thinking("True"), True)

        self.assertEqual(normalize_thinking(" FUTURE_LEVEL "), "future_level")
        self.assertEqual(normalize_thinking("high"), "high")
        self.assertEqual(normalize_thinking("medium"), "medium")
        self.assertEqual(normalize_thinking("low"), "low")

        with self.assertRaises(ValueError):
            normalize_thinking(123)

        self.assertEqual(format_thinking(False), "None")
        self.assertEqual(format_thinking(None), "None")
        self.assertEqual(format_thinking(True), "True")
        self.assertEqual(format_thinking("future_level"), "future_level")
        self.assertEqual(format_thinking("high"), "high")

    def test_stage_settings_accepts_arbitrary_normalized_thinking_and_persists(self) -> None:
        self.assertEqual(StageSettings(thinking=" FUTURE_LEVEL ").thinking, "future_level")
        self.assertEqual(StageSettings(thinking="None").thinking, False)
        self.assertEqual(StageSettings(thinking=True).thinking, True)
        self.assertEqual(StageSettings(thinking=False).thinking, False)

        with self.assertRaises(ValidationError):
            StageSettings.model_validate({"thinking": 123})

        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = AppConfig(
                session=SessionSettings(
                    frontend=StageSettings(thinking=" FUTURE_LEVEL "),
                    backend=StageSettings(thinking="None"),
                )
            )
            save_config(config, path)
            loaded = load_config(path)
            self.assertEqual(loaded.session.frontend.thinking, "future_level")
            self.assertEqual(loaded.session.backend.thinking, False)

            legacy_json = (
                '{"platforms": {}, "session": {'
                '"frontend": {"thinking": true}, '
                '"backend": {"thinking": false}'
                "}}"
            )
            path.write_text(legacy_json, encoding="utf-8")
            loaded_legacy = load_config(path)
            self.assertEqual(loaded_legacy.session.frontend.thinking, True)
            self.assertEqual(loaded_legacy.session.backend.thinking, False)

    def test_session_settings_and_tabs_support_arbitrary_thinking(self) -> None:
        config = AppConfig(
            platforms={"primary": PlatformConfig(api_key="key", models=["model-a"])},
            session=SessionSettings(
                frontend=StageSettings(thinking="future_level"),
                backend=StageSettings(thinking=False),
            ),
        )

        tabs = settings_tabs(config)
        frontend_thinking_widget = next(
            w for w in tabs[0].inputs if w.id == "frontend_thinking"
        )
        backend_thinking_widget = next(
            w for w in tabs[1].inputs if w.id == "backend_thinking"
        )

        self.assertIsInstance(frontend_thinking_widget, TextInput)
        self.assertIsInstance(backend_thinking_widget, TextInput)
        self.assertEqual(frontend_thinking_widget.initial, "future_level")
        self.assertEqual(backend_thinking_widget.initial, "None")

        from_ui = session_settings(
            config,
            {
                "frontend_platform": "primary",
                "frontend_model": "model-a",
                "frontend_thinking": " FUTURE_LEVEL ",
                "backend_platform": "primary",
                "backend_model": "model-a",
                "backend_thinking": "None",
            },
        )
        self.assertEqual(from_ui.frontend.thinking, "future_level")
        self.assertEqual(from_ui.backend.thinking, False)

    def test_update_settings_saves_arbitrary_normalized_thinking(self) -> None:
        config = AppConfig(
            platforms={"primary": PlatformConfig(api_key="key", models=["model-a"])}
        )
        user_session = MagicMock()
        session_values = {"config": config}
        user_session.get.side_effect = lambda k, d=None: session_values.get(k, d)
        user_session.set.side_effect = session_values.__setitem__
        chat_settings = MagicMock()
        chat_settings.refresh = AsyncMock()
        toast = AsyncMock()

        values = {
            "frontend_platform": "primary",
            "frontend_model": "model-a",
            "frontend_thinking": " FUTURE_LEVEL ",
        }

        with (
            patch.object(handlers, "save_session_settings") as save,
            patch.object(handlers.cl, "user_session", user_session),
            patch.object(handlers.cl, "ChatSettings", return_value=chat_settings),
            patch.object(handlers.ui, "toast", toast),
        ):
            anyio.run(handlers.update_settings, values)

        toast.assert_not_called()
        save.assert_called_once()
        saved_settings = save.call_args[0][1]
        self.assertEqual(saved_settings.frontend.thinking, "future_level")
        chat_settings.refresh.assert_awaited_once()

    def test_edit_settings_draft_with_thinking_refreshes_safely(self) -> None:
        config = AppConfig(
            platforms={"primary": PlatformConfig(api_key="key", models=["model-a"])}
        )
        user_session = MagicMock()
        session_values = {
            "config": config,
            "settings_draft": ("primary", "primary", "edit", "primary"),
        }
        user_session.get.side_effect = lambda k, d=None: session_values.get(k, d)
        user_session.set.side_effect = session_values.__setitem__
        chat_settings = MagicMock()
        chat_settings.refresh = AsyncMock()

        draft_values = {
            "admin_action": "add",
            "frontend_platform": "primary",
            "frontend_model": "model-a",
            "frontend_thinking": " FUTURE_LEVEL ",
            "backend_thinking": "None",
        }

        with (
            patch.object(handlers, "load_config", return_value=config),
            patch.object(handlers, "settings_tabs", wraps=handlers.settings_tabs) as tabs_spy,
            patch.object(handlers.cl, "user_session", user_session),
            patch.object(handlers.cl, "ChatSettings", return_value=chat_settings),
        ):
            anyio.run(handlers.edit_settings, draft_values)

        chat_settings.refresh.assert_awaited_once()
        self.assertEqual(session_values["settings_draft"][2], "add")
        tabs_spy.assert_called_once()

    def test_openai_thinking_maps_known_values_and_passes_unknown_values(self) -> None:
        platform = PlatformConfig(channel="OpenAI")
        for value, expected in ((True, "medium"), (False, "none"), ("high", "high"), ("max", "max")):
            self.assertEqual(_thinking_settings(platform, value), {"openai_reasoning_effort": expected})
        for channel in ("gemini", "claude"):
            self.assertEqual(_thinking_settings(PlatformConfig(channel=channel), "max"), {"thinking": "max"})

    def test_generation_surfaces_platform_thinking_rejection_after_passthrough(self) -> None:
        requests: list[httpx.Request] = []

        def reject(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(400, json={"error": {"message": "unsupported effort max", "type": "invalid_request_error"}})

        client = AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(reject)))
        model = OpenAIChatModel("gpt-5", provider=OpenAIProvider(openai_client=client))
        platform = PlatformConfig(channel="openai", api_key="test-key")
        with patch("src.infrastructure.runtime.model_for", return_value=model):
            stages = build_stage_agents(
                frontend_platform=platform,
                frontend_model_name="gpt-5",
                frontend_thinking="max",
            )
        runtime = TurnRuntime(stage_agents=stages, backend_agents_enabled=False)
        session = ChatSession("Tester", streaming=False, runtime=runtime, catalog=ModCatalog((), {}))

        async def run_failing_generation() -> None:
            with self.assertRaises(ProviderError) as raised:
                async for _ in session.events("hello", []):
                    pass
            self.assertIn("max", str(raised.exception))
            self.assertNotIn("validation errors", str(raised.exception))
            self.assertIn("unsupported effort max", str(raised.exception))
            self.assertEqual(len(requests), 1)
            self.assertEqual(json.loads(requests[0].content)["reasoning_effort"], "max")

        try:
            anyio.run(run_failing_generation)
        finally:
            anyio.run(session.aclose)
            anyio.run(_close_stage_agents, stages)
