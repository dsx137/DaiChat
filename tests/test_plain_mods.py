from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import anyio
import httpx
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from src.infrastructure.config import AppConfig, PlatformConfig, load_config, save_config
from src.ui.handlers import _session_for
from src.ui.settings import session_settings, settings_tabs


class PlainModTests(unittest.TestCase):
    def test_frontend_mods_path_is_data_mods(self) -> None:
        from src.infrastructure.config import FRONTEND_MODS_PATH

        self.assertEqual(FRONTEND_MODS_PATH, Path("data") / "mods")

    def test_legacy_selection_survives_loading_settings_and_saving(self) -> None:
        # Given
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            selected = ["second.any", "missing.txt", "first.txt"]
            path.write_text(json.dumps({"session": {
                "frontend": {"mods": selected}, "backend": {"mods": ["old.yaml"]},
                "backend_agents_enabled": True,
            }}), encoding="utf-8")
            # When
            config = load_config(path)
            config.session = session_settings(config, {"frontend_preset": "system:\n{mod}"})
            save_config(config, path)
            # Then
            self.assertEqual(load_config(path).session.frontend.mods, selected)
            saved = json.loads(path.read_text(encoding="utf-8"))["session"]
            self.assertNotIn("backend", saved)
            self.assertNotIn("backend_agents_enabled", saved)

    def test_discovery_and_expansion_keep_files_as_plain_text(self) -> None:
        from src.infrastructure.mods import discover_frontend_mods, expand_frontend_mods

        # Given
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            structured = '- name: Root\n  desc: "{nickname}"\n  details: [invalid\n'
            (directory / "second.yaml").write_text(structured, encoding="utf-8")
            (directory / "first.any").write_text("{date} {unknown} {mod}", encoding="utf-8")
            (directory / "nested").mkdir()
            (directory / "nested" / "ignored.txt").write_text("ignored", encoding="utf-8")
            # When
            mods = discover_frontend_mods(directory, {"nickname": "Tester", "date": "DATE"})
            expanded = expand_frontend_mods(mods, ["second.yaml", "missing", "first.any"])
            # Then
            self.assertEqual(list(mods), ["first.any", "second.yaml"])
            self.assertEqual(expanded, structured.replace("{nickname}", "Tester") + "\n\nDATE {unknown} {mod}")
            self.assertEqual(expand_frontend_mods(mods, []), "")
            self.assertEqual(expand_frontend_mods(mods, ["first.any", "first.any"]), "DATE {unknown} {mod}\n\nDATE {unknown} {mod}")
            self.assertEqual(discover_frontend_mods(directory / "absent", {}), {})

    def test_empty_selection_removes_preset_mod_placeholder(self) -> None:
        from src.core.context import CurrentUserInput, ProjectionInput, project_prompt
        from src.core.turns import Conversation

        # Given / When
        projection = project_prompt(ProjectionInput(
            conversation=Conversation(), preset="system:\nBEGIN{mod}END\n\nuser_send:\n{mod}{prompt}",
            default_nickname="Tester", current_user=CurrentUserInput("INPUT"),
            timestamp=datetime(2026, 10, 10),
        ))
        # Then
        self.assertEqual(projection.system, "BEGINEND")
        self.assertEqual(projection.current.content, "INPUT")

    def test_explicit_ui_deselection_clears_saved_selection(self) -> None:
        from src.infrastructure.config import SessionSettings, StageSettings

        # Given
        config = AppConfig(session=SessionSettings(frontend=StageSettings(mods=["old.txt"])))
        # When
        settings = session_settings(config, {"frontend_mods": []})
        # Then
        self.assertEqual(settings.frontend.mods, [])

    def test_ui_selected_modules_reach_actual_frontend_request(self) -> None:
        # Given
        requests: list[httpx.Request] = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 0,
                "model": "gpt-5", "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "OUTPUT"}}],
            })

        client = AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
        model = OpenAIChatModel("gpt-5", provider=OpenAIProvider(openai_client=client))
        config = AppConfig(platforms={"test": PlatformConfig(api_key="test", models=["gpt-5"])})
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            structured = '- name: Root\n  desc: {nickname}\n  info: {date}\n  details: [invalid\n'
            (directory / "z.yaml").write_text(structured, encoding="utf-8")
            (directory / "a.txt").write_text("A {unknown} {mod}", encoding="utf-8")
            (directory / "unused.txt").write_text("UNUSED", encoding="utf-8")
            with (
                patch("src.ui.settings.FRONTEND_MODS_PATH", directory),
                patch("src.infrastructure.runtime.FRONTEND_MODS_PATH", directory),
                patch("src.infrastructure.runtime.model_for", return_value=model),
                patch("src.infrastructure.runtime.datetime") as clock,
            ):
                clock.now.return_value = datetime(2026, 10, 10, 12, 30)
                settings = session_settings(config, {
                    "nickname": "Tester", "frontend_streaming": False,
                    "frontend_preset": "system:\n{mod}\n\nuser:\n{mod}\n\nuser_send:\n{mod}\n{prompt}",
                    "frontend_mods": ["z.yaml", "missing.txt", "a.txt"],
                })
                config.session = settings
                tabs = settings_tabs(config)
                widget = next(widget for widget in tabs[0].inputs if widget.id == "frontend_mods")
                self.assertEqual(widget.values, ["a.txt", "unused.txt", "z.yaml"])
                self.assertEqual(widget.initial, ["z.yaml", "a.txt"])
                self.assertEqual(tabs[0].label, "预设配置")
                session = _session_for(config, settings)
            # When
            async def generate() -> None:
                try:
                    async for _ in session.events("INPUT", []):
                        pass
                finally:
                    await session.aclose()

            anyio.run(generate)
        # Then
        expanded = structured.replace("{nickname}", "Tester").replace("{date}", "2026-10-10 12:30:00") + "\n\nA {unknown} {mod}"
        payload = json.loads(requests[0].content)
        self.assertEqual(len(requests), 1)
        self.assertEqual(payload["messages"][0]["content"], expanded.strip())
        self.assertEqual(payload["messages"][1], {"role": "user", "content": expanded.strip()})
        self.assertEqual(payload["messages"][-1], {"role": "user", "content": expanded + "\nINPUT"})
        self.assertNotIn("tools", payload)
        self.assertEqual(
            [(message.role.value, message.content) for message in session.conversation.messages()],
            [("user", "INPUT"), ("assistant", "OUTPUT")],
        )
