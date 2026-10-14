from __future__ import annotations

import unittest
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from unittest.mock import PropertyMock, patch

import anyio
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits

from src.core.chat import ChatSession
from src.core.context import (
    CurrentUserInput,
    ContextContractError,
    ProjectionInput,
    project_prompt,
    restore_transaction,
    snapshot_transaction,
    strip_provider_content,
)
from src.core.messages import Attachment, Message, Role
from src.infrastructure.runtime import StageAgents, TurnRuntime
from src.core.turns import (
    AssistantTurn,
    Conversation,
    TurnId,
    UserTurn,
)


def make_session() -> ChatSession:
    return ChatSession("Default", streaming=False)


class CurrentPromptCharacterizationTests(unittest.TestCase):
    def test_reconfigure_closes_previous_runtime_and_updates_frontend_settings(self) -> None:
        # Given
        async def stream_function(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield "reply"

        previous = TurnRuntime(StageAgents(
            Agent(FunctionModel(stream_function=stream_function)), UsageLimits()
        ))
        replacement = TurnRuntime(StageAgents(
            Agent(FunctionModel(stream_function=stream_function)), UsageLimits()
        ))
        session = ChatSession("Default", streaming=False, runtime=previous)
        session.load_preset("system:\nOLD\n\nuser_send:\nOLD[{prompt}]")

        async def reconfigure() -> None:
            # When
            await session.reconfigure(
                replacement, True,
                "system:\nNEW\n\nuser:\nEXAMPLE\n\nuser_send:\nNEW[{prompt}]",
            )
            # Then
            self.assertTrue(previous._closed)
            self.assertIs(session.runtime, replacement)
            self.assertFalse(replacement._closed)
            self.assertTrue(session.streaming)
            self.assertEqual(session.system, "NEW")
            self.assertEqual(
                [(message.role, message.content) for message in session.preset],
                [(Role.USER, "EXAMPLE")],
            )
            self.assertEqual(session.user_send, "NEW[{prompt}]")
            await session.aclose()

        anyio.run(reconfigure)

    def test_load_preset_parses_system_preset_messages_and_user_send(self) -> None:
        session = make_session()
        preset = (
            "system:\nSYSTEM {mod}\n\n"
            "user:\nPRESET USER\n\n"
            "assistant:\nPRESET ASSISTANT\n\n"
            "user_send:\n{nickname}|{date}|{prompt}\n\n"
            "nickname:\nPreset Name"
        )

        session.load_preset(preset)

        self.assertEqual(session.system, "SYSTEM {mod}")
        self.assertEqual(
            [(message.role, message.content) for message in session.preset],
            [(Role.USER, "PRESET USER"), (Role.ASSISTANT, "PRESET ASSISTANT")],
        )
        self.assertEqual(session.user_send, "{nickname}|{date}|{prompt}")
        self.assertEqual(session.nickname, "Preset Name")


@dataclass(frozen=True, slots=True)
class FakePydanticToolMessage:
    content: str


class DeterministicProjectionTests(unittest.TestCase):
    def test_projection_and_transaction_reject_non_narrative_history(self) -> None:
        # Given
        conversation = Conversation()
        with patch.object(Conversation, "raw_history", new_callable=PropertyMock) as history:
            history.return_value = (FakePydanticToolMessage("tool"),)
            # When / Then
            with self.assertRaises(ContextContractError):
                snapshot_transaction(conversation)
            with self.assertRaises(ContextContractError):
                project_prompt(ProjectionInput(
                    conversation=conversation, preset="", default_nickname="Default",
                    current_user=CurrentUserInput("CURRENT"), timestamp=datetime(2026, 10, 10),
                ))

    def test_project_prompt_strips_hidden_and_thinking_preset_sections(self) -> None:
        conversation = Conversation()
        input = ProjectionInput(
            conversation=conversation,
            preset=(
                'system:\n<thinking>SYSTEM THINKING</thinking>SYSTEM <template id="hiddenContent-1">HIDDEN</template>\n\n'
                'user:\n<thinking>USER THINKING</thinking>PRESET USER <template id="hiddenContent-2">HIDDEN</template>\n\n'
                'assistant:\n<thinking>ASSISTANT THINKING</thinking>PRESET ASSISTANT <template id="hiddenContent-3">HIDDEN</template>'
            ),
            default_nickname="Default",
            current_user=CurrentUserInput("CURRENT"),
            timestamp=datetime(2026, 8, 21, 12, 34, 56),
        )

        projection = project_prompt(input)

        self.assertEqual(projection.system, "SYSTEM")
        self.assertEqual(
            [(message.role, message.content) for message in projection.history],
            [(Role.USER, "PRESET USER"), (Role.ASSISTANT, "PRESET ASSISTANT")],
        )

    def test_project_prompt_retains_historical_attachment_identity_and_data(self) -> None:
        conversation = Conversation(lambda: TurnId("turn-1"))
        attachment = Attachment("history.png", "image/png", b"history-image")
        conversation.append_user("HISTORICAL USER", (attachment,))
        input = ProjectionInput(
            conversation=conversation,
            preset="",
            default_nickname="Default",
            current_user=CurrentUserInput("CURRENT"),
            timestamp=datetime(2026, 8, 21, 12, 34, 56),
        )

        projection = project_prompt(input)

        historical = projection.history[0]
        self.assertIs(historical.attachments[0], attachment)
        self.assertEqual(historical.attachments[0].data, b"history-image")

    def test_transaction_snapshot_restores_historical_attachments_without_aliasing_lists(self) -> None:
        conversation = Conversation(lambda: TurnId("turn-1"))
        attachment = Attachment("history.png", "image/png", b"history-image")
        turn_id = conversation.append_user("HISTORICAL USER", (attachment,))
        conversation.append_assistant(turn_id, "ASSISTANT")
        transaction = snapshot_transaction(conversation)

        conversation.replace_raw_history(())
        restore_transaction(conversation, transaction)
        self.assertEqual(
            conversation.raw_history,
            (UserTurn(turn_id, "HISTORICAL USER", (attachment,)), AssistantTurn(turn_id, "ASSISTANT")),
        )
        self.assertIs(conversation.raw_history[0].attachments[0], attachment)
        conversation.replace_raw_history(())

        self.assertEqual(transaction.raw_history[0].attachments, (attachment,))
        self.assertIs(transaction.raw_history[0].attachments[0], attachment)

    def test_strip_provider_content_removes_closed_and_open_hidden_templates(self) -> None:
        closed = 'keep<template id="hiddenContent-closed">secret</template>after'
        open_template = 'keep<template id="hiddenContent-open">secret'

        self.assertEqual(strip_provider_content(closed), "keepafter")
        self.assertEqual(strip_provider_content(open_template), "keep")
