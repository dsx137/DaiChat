from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import anyio

from src.core.chat import ChatSession
from src.infrastructure.config import (
    AppConfig,
    PlatformConfig,
    SessionSettings,
    load_config,
    save_session_settings,
)
from src.ui import handlers
from src.ui.platforms import platform_settings
from src.ui.settings import settings_tabs


class SettingsHandlerTests(unittest.TestCase):
    def test_platform_settings_treats_empty_text_inputs_as_blank(self) -> None:
        values = {
            "admin_action": "add",
            "admin_name": None,
            "admin_channel": "openai",
            "admin_models": [],
            "admin_base_url": None,
            "admin_api_key": None,
            "admin_confirm_delete": False,
        }

        settings = platform_settings(AppConfig(), values)

        self.assertEqual(settings.name, "")
        self.assertEqual(settings.base_url, "")
        self.assertEqual(settings.api_key, "")

    def test_stop_generation_cancels_active_job_and_reconciles_state(self) -> None:
        session = ChatSession("Tester", streaming=False)
        jobs = MagicMock()
        values = {"session": session, "generation_active": True}
        user_session = MagicMock()
        user_session.get.side_effect = lambda key, default=None: values.get(key, default)
        user_session.set.side_effect = values.__setitem__

        with (
            patch.object(handlers, "generation_jobs", jobs),
            patch.object(handlers.cl, "user_session", user_session),
            patch.object(handlers.chat_context, "get", return_value=[]),
            patch.object(session, "cancel") as cancel,
            patch.object(handlers.ui, "toast", AsyncMock()),
        ):
            anyio.run(handlers.stop_generation)

        jobs.cancel.assert_called_once_with(session)
        cancel.assert_called_once_with()
        self.assertFalse(values["generation_active"])

    def test_end_chat_keeps_user_session_for_reconnection(self) -> None:
        session = ChatSession("Tester", streaming=False)
        session_values = {"session": session}
        user_session = MagicMock()
        user_session.get.side_effect = lambda key, default=None: session_values.get(
            key, default
        )
        user_session.set.side_effect = session_values.__setitem__

        with (
            patch.object(
                handlers,
                "context",
                SimpleNamespace(session=SimpleNamespace(id="session-1", to_clear=False)),
            ),
            patch.object(handlers.cl, "user_session", user_session),
            patch.object(session, "cancel") as cancel,
            patch.object(session, "aclose", AsyncMock()) as close,
        ):
            anyio.run(handlers.end_chat)

        cancel.assert_not_called()
        close.assert_not_awaited()
        self.assertIs(session_values["session"], session)

    def test_end_chat_closes_user_session_once_on_explicit_clear(self) -> None:
        session = ChatSession("Tester", streaming=False)
        session_values = {"session": session}
        user_session = MagicMock()
        user_session.get.side_effect = lambda key, default=None: session_values.get(
            key, default
        )
        user_session.set.side_effect = session_values.__setitem__
        close = AsyncMock()
        jobs = MagicMock()

        with (
            patch.object(
                handlers,
                "context",
                SimpleNamespace(session=SimpleNamespace(id="session-2", to_clear=True)),
            ),
            patch.object(handlers.cl, "user_session", user_session),
            patch.object(handlers, "generation_jobs", jobs),
            patch.object(session, "aclose", close),
        ):
            anyio.run(handlers.end_chat)
            anyio.run(handlers.end_chat)

        close.assert_awaited_once_with()
        jobs.clear.assert_has_calls([call("session-2", session), call("session-2")])
        self.assertIsNone(session_values["session"])

    def test_settings_tabs_have_required_labels_and_control_ownership(self) -> None:
        config = AppConfig(
            platforms={"primary": PlatformConfig(api_key="key", models=["model-a"])}
        )

        tabs = settings_tabs(config)

        self.assertEqual(
            [(tab.id, tab.label) for tab in tabs],
            [
                ("frontend", "前台配置"),
                ("backend", "后台配置"),
                ("platform", "平台管理"),
                ("backend_agents", "其他配置"),
            ],
        )
        self.assertEqual(
            {widget.id for widget in tabs[0].inputs},
            {
                "frontend_platform",
                "frontend_model",
                "frontend_thinking",
                "frontend_streaming",
                "frontend_preset",
                "frontend_mods",
            },
        )
        self.assertEqual(
            {widget.id for widget in tabs[1].inputs},
            {
                "backend_platform",
                "backend_model",
                "backend_thinking",
                "backend_streaming",
                "backend_preset",
                "backend_mods",
            },
        )
        self.assertEqual(
            {widget.id for widget in tabs[3].inputs},
            {"nickname", "backend_agents_enabled"},
        )

    def test_platform_tab_exposes_add_edit_and_delete_controls(self) -> None:
        config = AppConfig(
            platforms={"primary": PlatformConfig(api_key="key", models=["model-a"])}
        )

        add_tab = settings_tabs(config, {"admin_action": "add"})[2]
        delete_tab = settings_tabs(
            config,
            {"admin_action": "delete", "admin_platform": "primary"},
        )[2]

        self.assertEqual(add_tab.id, "platform")
        self.assertTrue(
            {"admin_name", "admin_channel", "admin_models", "admin_api_key", "admin_base_url"}
            <= {widget.id for widget in add_tab.inputs}
        )
        self.assertIn("admin_confirm_delete", {widget.id for widget in delete_tab.inputs})

    def test_start_chat_loads_and_persists_session_settings(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = AppConfig()
            user_session = MagicMock()
            session_values = {}
            user_session.get.side_effect = lambda key, default=None: session_values.get(
                key, default
            )
            user_session.set.side_effect = session_values.__setitem__
            chat_settings = MagicMock()
            chat_settings.send = AsyncMock(return_value={})

            def persist(saved_config: AppConfig, settings: SessionSettings) -> None:
                save_session_settings(saved_config, settings, path)

            with (
                patch.object(handlers, "load_config", return_value=config) as load,
                patch.object(handlers, "save_session_settings", side_effect=persist) as save,
                patch.object(
                    handlers,
                    "context",
                    SimpleNamespace(
                        session=SimpleNamespace(id="start-session", to_clear=False)
                    ),
                ),
                patch.object(handlers.cl, "user_session", user_session),
                patch.object(handlers.cl, "ChatSettings", return_value=chat_settings),
                patch.object(handlers.ui, "toast", AsyncMock()),
            ):
                anyio.run(handlers.start_chat)

            load.assert_called_once_with()
            save.assert_called_once()
            self.assertEqual(load_config(path).session, SessionSettings())
            self.assertIsInstance(session_values["session"], ChatSession)
            anyio.run(session_values["session"].aclose)

    def test_edit_settings_loads_config_and_refreshes_platform_form(self) -> None:
        config = AppConfig(
            platforms={"primary": PlatformConfig(api_key="key", models=["model-a"])}
        )
        user_session = MagicMock()
        session_values = {"settings_draft": ("primary", "primary", "edit", "primary")}
        user_session.get.side_effect = lambda key, default=None: session_values.get(
            key, default
        )
        user_session.set.side_effect = session_values.__setitem__
        chat_settings = MagicMock()
        chat_settings.refresh = AsyncMock()

        with (
            patch.object(handlers, "load_config", return_value=config) as load,
            patch.object(handlers.cl, "user_session", user_session),
            patch.object(handlers.cl, "ChatSettings", return_value=chat_settings),
        ):
            anyio.run(handlers.edit_settings, {"admin_action": "add"})

        load.assert_called_once_with()
        chat_settings.refresh.assert_awaited_once()
        self.assertEqual(session_values["settings_draft"][2], "add")

    def test_update_settings_applies_platform_and_persists_session(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = AppConfig()
            values = {
                "admin_action": "add",
                "admin_name": "primary",
                "admin_channel": "openai",
                "admin_models": ["model-a"],
                "admin_api_key": "key",
                "frontend_platform": "primary",
                "frontend_model": "model-a",
                "backend_agents_enabled": False,
                "nickname": "Tester",
            }
            user_session = MagicMock()
            session = ChatSession("Existing", streaming=False)
            session_values = {"config": config, "session": session}
            user_session.get.side_effect = lambda key, default=None: session_values.get(
                key, default
            )
            user_session.set.side_effect = session_values.__setitem__
            chat_settings = MagicMock()
            chat_settings.refresh = AsyncMock()

            def persist(saved_config: AppConfig, settings: SessionSettings) -> None:
                save_session_settings(saved_config, settings, path)

            with (
                patch.object(handlers, "save_session_settings", side_effect=persist) as save,
                patch.object(handlers.cl, "user_session", user_session),
                patch.object(handlers.cl, "ChatSettings", return_value=chat_settings),
            ):
                anyio.run(handlers.update_settings, values)

            save.assert_called_once()
            persisted = load_config(path)
            self.assertEqual(persisted.platforms["primary"].api_key, "key")
            self.assertEqual(persisted.session.frontend.model, "model-a")
            self.assertEqual(persisted.session.nickname, "Tester")
            self.assertIs(session_values["session"], session)
            self.assertEqual(session.nickname, "Tester")
            anyio.run(session.aclose)
