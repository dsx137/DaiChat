from __future__ import annotations

import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pydantic import ValidationError

from src.infrastructure.config import (
    AppConfig,
    ConfigError,
    PlatformConfig,
    PlatformSettings,
    SessionSettings,
    StageSettings,
    apply_platform_settings,
    load_config,
    save_config,
)


class ConfigPersistenceTests(unittest.TestCase):
    def test_load_config_wraps_invalid_utf8(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_bytes(b"\xff")

            with self.assertRaises(ConfigError) as raised:
                load_config(path)

        self.assertIsInstance(raised.exception.__cause__, UnicodeDecodeError)

    def test_load_config_ignores_removed_backend_and_mod_settings(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(
                '{"platforms": {}, "session": {"nickname": "Tester", '
                '"frontend": {"platform": "", "model": null, "mods": []}, '
                '"backend": {"platform": "old", "mods": ["old.yaml"]}, '
                '"backend_agents_enabled": true}}',
                encoding="utf-8",
            )

            config = load_config(path)

        self.assertEqual(config.session.nickname, "Tester")
        self.assertEqual(config.session.frontend, StageSettings())

    def test_chainlit_project_session_timeout_is_one_day(self) -> None:
        config_path = Path(__file__).parents[1] / ".chainlit" / "config.toml"

        config = tomllib.loads(config_path.read_text(encoding="utf-8"))

        self.assertEqual(config["project"]["session_timeout"], 86400)

    def test_config_round_trip_persists_nested_session(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = AppConfig(
                platforms={
                    "primary": PlatformConfig(
                        channel="openai",
                        api_key="key",
                        base_url="https://example.invalid/v1",
                        models=["model-a"],
                    )
                },
                session=SessionSettings(
                    frontend=StageSettings(
                        platform="primary",
                        model="model-a",
                        thinking=True,
                        preset="frontend preset",
                    ),
                    nickname="Tester",
                ),
            )

            save_config(config, path)

            self.assertEqual(load_config(path), config)

    def test_config_models_reject_removed_fields_and_null_api_keys(self) -> None:
        invalid_models = (
            (PlatformConfig, {"legacy": True}),
            (StageSettings, {"streaming_enabled": False}),
            (SessionSettings, {"streaming": False}),
            (AppConfig, {"selected_platform": "old"}),
            (PlatformSettings, {"admin_api_key": None}),
        )

        for model, payload in invalid_models:
            with self.subTest(model=model.__name__):
                with self.assertRaises(ValidationError):
                    model.model_validate(payload)

    def test_save_config_removes_temporary_file_when_fsync_fails(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text("original", encoding="utf-8")

            with patch("src.infrastructure.config.os.fsync", side_effect=OSError):
                with self.assertRaises(OSError):
                    save_config(AppConfig(), path)

            self.assertEqual(path.read_text(encoding="utf-8"), "original")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_add_platform_round_trips_through_persisted_config(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = AppConfig()

            apply_platform_settings(
                config,
                PlatformSettings(
                    admin_action="add",
                    admin_name=" primary ",
                    admin_channel="openai",
                    admin_models=[" model-a ", "model-a", "model-b"],
                    admin_base_url=" https://example.invalid/v1 ",
                    admin_api_key=" key ",
                ),
            )
            save_config(config, path)

            self.assertEqual(
                load_config(path).platforms["primary"],
                PlatformConfig(
                    channel="openai",
                    api_key="key",
                    base_url="https://example.invalid/v1",
                    models=["model-a", "model-b"],
                ),
            )

    def test_edit_platform_keeps_existing_key_when_key_is_blank(self) -> None:
        config = AppConfig(
            platforms={
                "primary": PlatformConfig(
                    channel="openai", api_key="existing", models=["model-a"]
                )
            }
        )

        apply_platform_settings(
            config,
            PlatformSettings(
                admin_action="edit",
                admin_platform="primary",
                admin_channel="gemini",
                admin_models=["model-b"],
                admin_base_url="https://example.invalid/google",
                admin_api_key="",
            ),
        )

        self.assertEqual(
            config.platforms["primary"],
            PlatformConfig(
                channel="gemini",
                api_key="existing",
                base_url="https://example.invalid/google",
                models=["model-b"],
            ),
        )

    def test_delete_platform_clears_frontend_reference(self) -> None:
        config = AppConfig(
            platforms={"primary": PlatformConfig(api_key="key", models=["model-a"])},
            session=SessionSettings(
                frontend=StageSettings(platform="primary", model="model-a"),
            ),
        )

        apply_platform_settings(
            config,
            PlatformSettings(
                admin_action="delete",
                admin_platform="primary",
                admin_confirm_delete=True,
            ),
        )

        self.assertEqual(config.platforms, {})
        self.assertEqual(config.session.frontend, StageSettings())
