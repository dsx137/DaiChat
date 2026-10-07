from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import anyio
import httpx
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from src.infrastructure.config import AppConfig, PlatformConfig, SessionSettings, StageSettings
from src.infrastructure.mods import ModCatalog
from src.infrastructure.runtime import TurnRuntime, build_stage_agents
from src.ui.handlers import _session_for


class FrontendPresetTests(unittest.TestCase):
    def test_saved_frontend_preset_reaches_openai_on_first_request(self) -> None:
        requests: list[httpx.Request] = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={
                "id": "test-completion", "object": "chat.completion", "created": 0,
                "model": "gpt-5", "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "test-output"}}],
            })

        client = AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(respond)))
        model = OpenAIChatModel("gpt-5", provider=OpenAIProvider(openai_client=client))
        platform = PlatformConfig(api_key="test", models=["gpt-5"])
        with patch("src.infrastructure.runtime.model_for", return_value=model):
            stages = build_stage_agents(platform, "gpt-5", backend_agents_enabled=False)
        runtime = TurnRuntime(stages, backend_agents_enabled=False)
        settings = SessionSettings(frontend=StageSettings(
            platform="test", model="gpt-5", streaming=False,
            preset="system:\nSYS_MARKER\n\nuser:\nUSER_MARKER\n\nassistant:\nASSISTANT_MARKER\n\nuser_send:\nWRAP[{prompt}]",
        ), backend_agents_enabled=False)
        with patch("src.ui.handlers.build_runtime", return_value=(runtime, ModCatalog((), {}))):
            session = _session_for(AppConfig(), settings)

        async def generate() -> None:
            try:
                async for _ in session.events("INPUT_MARKER", []):
                    pass
            finally:
                await session.aclose()

        anyio.run(generate)
        self.assertEqual(len(requests), 1)
        messages = json.loads(requests[0].content)["messages"]
        self.assertIn("SYS_MARKER", messages[0]["content"])
        self.assertIn(messages[0]["role"], ("system", "developer"))
        self.assertEqual(messages[1], {"role": "user", "content": "USER_MARKER"})
        self.assertEqual(messages[2]["role"], "assistant")
        self.assertEqual(messages[2]["content"], "ASSISTANT_MARKER")
        self.assertEqual(messages[-1], {"role": "user", "content": "WRAP[INPUT_MARKER]"})
