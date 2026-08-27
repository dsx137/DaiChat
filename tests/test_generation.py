from __future__ import annotations

import unittest
from typing import TypeAlias
from unittest.mock import AsyncMock, patch

import anyio

from src.core.chat import ChatSession, ProviderError
from src.core.commands import GenerationIntent
from src.core.turns import Conversation
from src.ui import chat as ui
from src.ui import generation


class FakeMessage:
    def __init__(self, message_id: str = "", **kwargs: str) -> None:
        self.id = message_id or "generated"
        self.content = kwargs.get("content", "")
        self.type = kwargs.get("type", "")
        self.actions = []
        self.remove = AsyncMock()
        self.send = AsyncMock(side_effect=lambda: sent_messages.append(self))


class FakeUserSession:
    def __init__(self, values: dict[str, SessionValue]) -> None:
        self.values = values

    def get(self, key: str, default: SessionValue = None) -> SessionValue:
        return self.values.get(key, default)

    def set(self, key: str, value: SessionValue) -> None:
        self.values[key] = value


sent_messages: list[FakeMessage] = []
SessionValue: TypeAlias = ChatSession | list[ui.MessageBlock] | bool | None


class GenerationContractTests(unittest.TestCase):
    def test_new_conversation_has_no_generated_turns(self) -> None:
        self.assertEqual(Conversation().raw_history, ())

    def test_provider_failure_keeps_user_block_and_removes_reply(self) -> None:
        user_message = FakeMessage("user")
        reply_message = FakeMessage("reply")
        user_block = ui.MessageBlock(user_message)
        reply_block = ui.MessageBlock(reply_message, sent=False)
        values = {
            "session": ChatSession("Tester", True),
            "message_blocks": [user_block, reply_block],
        }
        user_session = FakeUserSession(values)
        generation_run = generation.GenerationRun(reply_block, "prompt", [], False)

        async def exercise() -> None:
            with (
                patch.object(generation.cl, "user_session", user_session),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(generation, "_prepare", AsyncMock(return_value=generation_run)),
                patch.object(
                    ui,
                    "render_events",
                    AsyncMock(side_effect=ProviderError("provider unavailable")),
                ),
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                await generation.run(GenerationIntent("send", "prompt"), user_message)
                toast.assert_awaited_once_with(
                    "模型请求失败：provider unavailable", "error"
                )

        anyio.run(exercise)
        self.assertEqual(values["message_blocks"], [user_block])
        reply_message.remove.assert_awaited_once()
        self.assertEqual(len(sent_messages), 1)
        self.assertEqual(sent_messages[0].type, "system_message")
        self.assertEqual(sent_messages[0].content, "模型请求失败：provider unavailable")
        sent_messages.clear()

    def test_empty_generation_keeps_user_block_and_shows_warning(self) -> None:
        user_message = FakeMessage("user")
        reply_message = FakeMessage("reply")
        user_block = ui.MessageBlock(user_message)
        reply_block = ui.MessageBlock(reply_message, sent=False)
        values = {
            "session": ChatSession("Tester", True),
            "message_blocks": [user_block, reply_block],
        }
        user_session = FakeUserSession(values)
        generation_run = generation.GenerationRun(reply_block, "prompt", [], False)

        async def exercise() -> None:
            with (
                patch.object(generation.cl, "user_session", user_session),
                patch.object(generation, "_prepare", AsyncMock(return_value=generation_run)),
                patch.object(ui, "render_events", AsyncMock()),
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                await generation.run(GenerationIntent("send", "prompt"), user_message)
                toast.assert_awaited_once_with(
                    "模型请求失败：Empty response from chat", "error"
                )

        anyio.run(exercise)
        self.assertEqual(values["message_blocks"], [user_block])
        reply_message.remove.assert_awaited_once()
