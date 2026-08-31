from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import anyio

from src.infrastructure.config import AppConfig, PlatformConfig
from src.ui import handlers
from src.ui.settings import session_settings, settings_tabs


class SettingsPlatformModelTests(unittest.TestCase):
    def test_invalid_model_uses_target_platform_first_model(self) -> None:
        config = AppConfig(
            platforms={
                "primary": PlatformConfig(models=["primary-model"]),
                "secondary": PlatformConfig(models=["secondary-model"]),
            }
        )

        settings = session_settings(
            config,
            {"frontend_platform": "secondary", "frontend_model": "primary-model"},
        )

        self.assertEqual(
            (settings.frontend.platform, settings.frontend.model),
            ("secondary", "secondary-model"),
        )

    def test_valid_shared_model_is_retained_for_changed_platform(self) -> None:
        config = AppConfig(
            platforms={
                "primary": PlatformConfig(models=["shared-model"]),
                "secondary": PlatformConfig(models=["shared-model", "other-model"]),
            }
        )

        settings = session_settings(
            config,
            {"backend_platform": "secondary", "backend_model": "shared-model"},
        )

        self.assertEqual(
            (settings.backend.platform, settings.backend.model),
            ("secondary", "shared-model"),
        )

    def test_empty_target_platform_stays_selected_and_refreshes_edit(self) -> None:
        config = AppConfig(
            platforms={
                "primary": PlatformConfig(models=["primary-model"]),
                "empty": PlatformConfig(),
            }
        )
        session_values = {
            "config": config,
            "settings_draft": ("primary", "primary", "edit", "primary"),
        }
        user_session = MagicMock()
        user_session.get.side_effect = lambda key, default=None: session_values.get(
            key, default
        )
        user_session.set.side_effect = session_values.__setitem__
        chat_settings = MagicMock()
        chat_settings.refresh = AsyncMock()

        async def exercise() -> None:
            with (
                patch.object(handlers.cl, "user_session", user_session),
                patch.object(handlers.cl, "ChatSettings", return_value=chat_settings),
                patch.object(handlers, "settings_tabs", return_value=[]),
            ):
                await handlers.edit_settings(
                    {
                        "frontend_platform": "empty",
                        "frontend_model": "__unconfigured__",
                    }
                )

        anyio.run(exercise)

        self.assertEqual(session_values["settings_draft"][0], "empty")
        chat_settings.refresh.assert_awaited_once_with()
