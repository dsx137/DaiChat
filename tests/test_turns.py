from __future__ import annotations

import json
import unittest

import anyio

from src.core.chat import ChatSession
from src.core.messages import Attachment, Message, Role
from src.core.turns import (
    AssistantTurn,
    ContractError,
    Conversation,
    DeleteOperation,
    MergeOperation,
    PostTurnSnapshot,
    SetOperation,
    Summary,
    TurnId,
    UserTurn,
    apply_patch,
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


def serialize_state_and_snapshots(conversation: Conversation) -> str:
    return json.dumps(
        [
            conversation.state,
            [(snapshot.turn_id, snapshot.state) for snapshot in conversation.snapshots],
        ],
        separators=(",", ":"),
        sort_keys=True,
    )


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

        complete_turns = conversation.validated_complete_turns()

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
        self.assertEqual(
            tuple(user_turn.turn_id for user_turn, _ in complete_turns),
            (first, second),
        )

    def test_messages_projects_complete_and_incomplete_narrative_turns(self) -> None:
        turn_ids = iter((TurnId("turn-1"), TurnId("turn-2")))
        conversation = Conversation(turn_ids.__next__)
        attachment = Attachment("history.png", "image/png", b"history-image")
        first = conversation.append_user("user-1", (attachment,))
        conversation.append_assistant(first, "assistant-1")
        second = conversation.append_user("user-2")
        conversation.summary = Summary("metadata")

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

    def test_initial_metadata_is_empty_and_separate_from_raw_history(self) -> None:
        conversation = Conversation()

        self.assertEqual(conversation.raw_history, ())
        self.assertIsNone(conversation.summary)
        self.assertEqual(conversation.state, {})
        self.assertEqual(conversation.snapshots, [])

    def test_stable_id_is_shared_by_raw_pair_and_post_turn_snapshot(self) -> None:
        turn_ids = iter((TurnId("turn-1"),))
        conversation = Conversation(turn_ids.__next__)

        turn_id = conversation.append_user("hello")
        conversation.append_assistant(turn_id, "hi")
        conversation.summary = Summary("older conversation")

        self.assertEqual(
            conversation.raw_history,
            (UserTurn(turn_id, "hello"), AssistantTurn(turn_id, "hi")),
        )
        self.assertEqual(conversation.snapshots, [PostTurnSnapshot(turn_id, {})])
        self.assertEqual(conversation.summary, Summary("older conversation"))

    def test_truncate_from_turn_restores_state_before_target(self) -> None:
        turn_ids = iter((TurnId("turn-1"), TurnId("turn-2")))
        conversation = Conversation(turn_ids.__next__)
        first = conversation.append_user("user-1")
        conversation.append_assistant(first, "assistant-1")
        conversation.apply_patch((SetOperation("/chapter", 1),))
        conversation.record_snapshot(first)
        second = conversation.append_user("user-2")
        conversation.append_assistant(second, "assistant-2")
        conversation.apply_patch((SetOperation("/chapter", 2),))
        conversation.record_snapshot(second)
        conversation.summary = Summary("compacted metadata")

        conversation.truncate_from(second)

        self.assertEqual(
            conversation.raw_history,
            (UserTurn(first, "user-1"), AssistantTurn(first, "assistant-1")),
        )
        self.assertEqual(conversation.state, {"chapter": 1})
        self.assertEqual(conversation.snapshots, [PostTurnSnapshot(first, {"chapter": 1})])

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


class JsonStatePatchTests(unittest.TestCase):
    def test_ordered_set_recursive_merge_delete_and_pointer_decoding(self) -> None:
        patched = apply_patch(
            {},
            (
                MergeOperation("", {"root": {"tags": ["atomic"]}}),
                SetOperation("/world", {"characters": {"alice": {"stats": {"hp": 10}}}}),
                MergeOperation("/world", {"characters": {"alice": {"stats": {"mp": 4}}}}),
                SetOperation("/a~1b/~0key", "decoded"),
                DeleteOperation("/world/missing"),
            ),
        )

        self.assertEqual(patched["a/b"]["~key"], "decoded")
        self.assertEqual(patched["world"]["characters"]["alice"]["stats"], {"hp": 10, "mp": 4})

    def test_invalid_pointer_and_forbidden_root_operations_are_rejected(self) -> None:
        for operation in (SetOperation("", 1), DeleteOperation(""), SetOperation("missing-slash", 1)):
            with self.subTest(operation=operation), self.assertRaises(ContractError):
                apply_patch({}, (operation,))
