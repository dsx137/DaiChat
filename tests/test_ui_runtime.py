from __future__ import annotations

import unittest

from src.infrastructure.config import AppConfig, PlatformConfig, SessionSettings, StageSettings
from src.infrastructure.runtime import build_runtime


class RuntimeConfigurationTests(unittest.TestCase):
    def test_missing_frontend_credentials_do_not_allocate_runtime(self) -> None:
        config = AppConfig(platforms={"frontend": PlatformConfig(channel="openai")})
        settings = SessionSettings(frontend=StageSettings(platform="frontend", model="model"))

        self.assertIsNone(build_runtime(config, settings))
