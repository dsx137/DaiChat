from __future__ import annotations

import unittest

import anyio

from src.core.chat import ChatSession
from src.core.messages import Attachment, Role
from src.core.turns import (
    AssistantTurn,
    ContractError,
    Conversation,
    TurnId,
    UserTurn,
)

FLAT_HISTORY = (
    (Role.USER, "user-1"),
    (Role.ASSISTANT, "assistant-1"),
    (Role.USER, "user-2"),
    (Role.ASSISTANT, "assistant-2"),
)


def make_flat_session() -> ChatSession:
    session = ChatSession("Tester", streaming=False)
    for index in range(0, len(FLAT_HISTORY), 2):
        turn_id = session.conversation.append_user(FLAT_HISTORY[index][1])
        session.conversation.append_assistant(turn_id, FLAT_HISTORY[index + 1][1])
    return session


class CurrentHistoryCharacterizationTests(unittest.TestCase):
    def test_flat_history_preserves_user_assistant_order(self) -> None:
        session = make_flat_session()

        observed = [(message.role, message.content) for message in session.conversation.messages()]

        self.assertEqual(observed, list(FLAT_HISTORY))

    def test_truncation_keeps_only_messages_before_flat_index(self) -> None:
        session = make_flat_session()

        session.conversation.truncate_after(session.conversation.messages()[0].metadata["turn_id"])

        self.assertEqual(
            [(message.role, message.content) for message in session.conversation.messages()],
            list(FLAT_HISTORY[:2]),
        )

    def test_back_from_complete_turn_keeps_previous_complete_turn(self) -> None:
        session = make_flat_session()

        async def go_back() -> bool:
            return await session.go_back()

        changed = anyio.run(go_back)

        self.assertTrue(changed)
        self.assertEqual(
            [(message.role, message.content) for message in session.conversation.messages()],
            list(FLAT_HISTORY[:2]),
        )


class ConversationContractTests(unittest.TestCase):
    def test_duplicate_turn_id_is_rejected_without_mutating_history(self) -> None:
        # Given
        conversation = Conversation(lambda: TurnId("same"))
        conversation.append_user("first")
        before = conversation.raw_history
        # When / Then
        with self.assertRaises(ContractError):
            conversation.append_user("duplicate")
        self.assertEqual(conversation.raw_history, before)

    def test_assistant_requires_matching_latest_user(self) -> None:
        # Given
        conversation = Conversation(lambda: TurnId("user"))
        # When / Then
        with self.assertRaises(ContractError):
            conversation.append_assistant(TurnId("user"), "orphan")
        turn_id = conversation.append_user("first")
        with self.assertRaises(ContractError):
            conversation.append_assistant(TurnId("other"), "mismatch")
        conversation.append_assistant(turn_id, "reply")
        with self.assertRaises(ContractError):
            conversation.append_assistant(turn_id, "duplicate")
        self.assertEqual(conversation.raw_history, (UserTurn(turn_id, "first"), AssistantTurn(turn_id, "reply")))

    def test_user_only_attempts_can_precede_later_complete_turns(self) -> None:
        turn_ids = iter(
            (TurnId("turn-1"), TurnId("failed-turn"), TurnId("turn-2"))
        )
        conversation = Conversation(turn_ids.__next__)
        first = conversation.append_user("user-1")
        conversation.append_assistant(first, "assistant-1")
        failed = conversation.append_user("failed-user")
        second = conversation.append_user("user-2")
        conversation.append_assistant(second, "assistant-2")

        self.assertEqual(
            conversation.raw_history,
            (
                UserTurn(first, "user-1"),
                AssistantTurn(first, "assistant-1"),
                UserTurn(failed, "failed-user"),
                UserTurn(second, "user-2"),
                AssistantTurn(second, "assistant-2"),
            ),
        )

    def test_messages_projects_complete_and_incomplete_narrative_turns(self) -> None:
        turn_ids = iter((TurnId("turn-1"), TurnId("turn-2")))
        conversation = Conversation(turn_ids.__next__)
        attachment = Attachment("history.png", "image/png", b"history-image")
        first = conversation.append_user("user-1", (attachment,))
        conversation.append_assistant(first, "assistant-1")
        second = conversation.append_user("user-2")

        messages = conversation.messages()

        self.assertIsInstance(messages, tuple)
        self.assertEqual(
            [(message.role, message.content, message.metadata["turn_id"]) for message in messages],
            [
                (Role.USER, "user-1", first),
                (Role.ASSISTANT, "assistant-1", first),
                (Role.USER, "user-2", second),
            ],
        )
        self.assertIs(messages[0].attachments[0], attachment)

    def test_initial_and_cleared_raw_history_are_empty(self) -> None:
        conversation = Conversation()

        self.assertEqual(conversation.raw_history, ())
        turn_id = conversation.append_user("user")
        conversation.append_assistant(turn_id, "reply")
        retained = conversation.raw_history

        conversation.clear()

        self.assertEqual(conversation.raw_history, ())
        self.assertEqual(retained, (UserTurn(turn_id, "user"), AssistantTurn(turn_id, "reply")))

    def test_stable_id_is_shared_by_raw_pair(self) -> None:
        turn_ids = iter((TurnId("turn-1"),))
        conversation = Conversation(turn_ids.__next__)

        turn_id = conversation.append_user("hello")
        conversation.append_assistant(turn_id, "hi")

        self.assertEqual(
            conversation.raw_history,
            (UserTurn(turn_id, "hello"), AssistantTurn(turn_id, "hi")),
        )

    def test_truncate_from_turn_keeps_history_before_target(self) -> None:
        turn_ids = iter((TurnId("turn-1"), TurnId("turn-2")))
        conversation = Conversation(turn_ids.__next__)
        first = conversation.append_user("user-1")
        conversation.append_assistant(first, "assistant-1")
        second = conversation.append_user("user-2")
        conversation.append_assistant(second, "assistant-2")

        conversation.truncate_from(second)

        self.assertEqual(
            conversation.raw_history,
            (UserTurn(first, "user-1"), AssistantTurn(first, "assistant-1")),
        )

    def test_back_removes_only_latest_attempt_after_user_only_failure(self) -> None:
        session = ChatSession("Tester", streaming=False)
        first = session.conversation.append_user("user-1")
        session.conversation.append_assistant(first, "assistant-1")
        failed = session.conversation.append_user("failed-user")
        second = session.conversation.append_user("user-2")
        session.conversation.append_assistant(second, "assistant-2")

        changed = anyio.run(session.go_back)

        self.assertTrue(changed)
        self.assertEqual(
            session.conversation.raw_history,
            (
                UserTurn(first, "user-1"),
                AssistantTurn(first, "assistant-1"),
                UserTurn(failed, "failed-user"),
            ),
        )
