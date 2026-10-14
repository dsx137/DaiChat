from __future__ import annotations

import unittest
from collections.abc import AsyncIterator

import anyio
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits

from src.core.chat import ChatSession, ProviderError
from src.core.turns import AssistantTurn, UserTurn
from src.infrastructure.runtime import StageAgents, TurnRuntime


class MutationTests(unittest.TestCase):
    def test_failed_regeneration_does_not_resurrect_replaced_branch(self) -> None:
        # Given
        async def stream_function(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield "partial"
            raise ProviderError("failed")

        runtime = TurnRuntime(StageAgents(
            Agent(FunctionModel(stream_function=stream_function)), UsageLimits()
        ))
        session = ChatSession("Tester", streaming=True, runtime=runtime)
        original = session.conversation.append_user("original")
        session.conversation.append_assistant(original, "old reply")
        later = session.conversation.append_user("later")
        session.conversation.append_assistant(later, "later reply")

        async def regenerate() -> None:
            # When
            try:
                with self.assertRaises(ProviderError):
                    async for _ in session.events(
                        "replacement", [], replacement_turn_id=original
                    ):
                        pass
            finally:
                await session.aclose()

        anyio.run(regenerate)
        # Then
        records = session.conversation.raw_history
        self.assertEqual(len(records), 1)
        self.assertIsInstance(records[0], UserTurn)
        self.assertEqual(records[0].content, "replacement")
        self.assertNotEqual(records[0].turn_id, original)

    def test_older_continuation_keeps_suffix_until_reply_is_committed(self) -> None:
        # Given
        async def stream_function(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield " extension"

        runtime = TurnRuntime(StageAgents(
            Agent(FunctionModel(stream_function=stream_function)), UsageLimits()
        ))
        session = ChatSession("Tester", streaming=True, runtime=runtime)
        first = session.conversation.append_user("first")
        session.conversation.append_assistant(first, "reply")
        later = session.conversation.append_user("later")
        session.conversation.append_assistant(later, "later reply")
        before = session.conversation.raw_history

        async def continue_reply() -> None:
            # When / Then
            try:
                async for _ in session.events(
                    "continue", [], continuing=True, continuation_turn_id=first
                ):
                    self.assertEqual(session.conversation.raw_history, before)
                self.assertEqual(
                    session.conversation.raw_history,
                    (UserTurn(first, "first"), AssistantTurn(first, "reply extension")),
                )
            finally:
                await session.aclose()

        anyio.run(continue_reply)
