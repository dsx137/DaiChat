from __future__ import annotations

import unittest
from dataclasses import dataclass

import anyio
from chainlit.input_widget import Select

from src.infrastructure.config import (
    AppConfig,
    PlatformConfig,
    SessionSettings,
    StageSettings,
)
from src.infrastructure.mods import BackendCatalog, BackendEntry, ModPart
from src.infrastructure.runtime import (
    _catalog_instructions,
    _close_stage_agents,
    build_runtime,
    build_stage_agents,
)
from src.ui.handlers import _session_for
from src.ui.settings import session_settings, settings_tabs


@dataclass(frozen=True, slots=True)
class _CatalogContext:
    deps: BackendCatalog


class RuntimeConfigurationTests(unittest.TestCase):
    def test_missing_frontend_credentials_do_not_allocate_runtime(self) -> None:
        config = AppConfig(platforms={"frontend": PlatformConfig(channel="openai")})
        settings = SessionSettings(frontend=StageSettings(platform="frontend", model="model"))

        self.assertIsNone(build_runtime(config, settings))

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
            self.assertIsNone(session.runtime.backend_catalog)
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

        disabled_runtime = build_runtime(config, disabled)
        enabled_runtime = build_runtime(config, enabled)
        self.assertIsNotNone(disabled_runtime)
        self.assertIsNotNone(enabled_runtime)
        assert disabled_runtime is not None
        assert enabled_runtime is not None
        try:
            self.assertIsNone(disabled_runtime.backend_catalog)
            self.assertIsNone(disabled_runtime.stage_agents.assembler)
            self.assertIsNone(disabled_runtime.stage_agents.scriber)
            self.assertIsNone(disabled_runtime.stage_agents.compactor)
            self.assertIsNotNone(enabled_runtime.backend_catalog)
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
            self.assertEqual(
                set(stages.assembler._function_toolset.tools),
                {"load_backend_mod", "drop_backend_mod"},
            )
            self.assertEqual(stages.chatter._function_toolset.tools, {})
            self.assertEqual(stages.scriber._function_toolset.tools, {})
        finally:
            anyio.run(_close_stage_agents, stages)

    def test_backend_instructions_show_catalog_and_loaded_roots(self) -> None:
        catalog = BackendCatalog(
            (BackendEntry("root.yaml", "Root", "Root description"),),
            {
                "root.yaml": ModPart(
                    name="Root",
                    desc="Root description",
                    info="Root info",
                    details=(
                        ModPart(
                            name="Child",
                            desc="Child description",
                            info="Deep info",
                        ),
                    ),
                )
            },
        )

        instructions = _catalog_instructions(_CatalogContext(deps=catalog))

        self.assertIn(
            "- root.yaml: Root description",
            instructions,
        )
        self.assertIn("Root: Root description\nRoot info\n- Child: Child description", instructions)
        self.assertNotIn("Deep info", instructions)
        self.assertNotIn("raw content", instructions)
        self.assertNotIn("progressive section", instructions)
        self.assertNotIn("read_backend_mod", instructions)
