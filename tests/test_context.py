from __future__ import annotations

import unittest
from dataclasses import dataclass
from datetime import datetime

from src.core.chat import ChatSession
from src.core.context import (
    AssemblerStateContext,
    ContextContractError,
    CurrentUserInput,
    ProjectionInput,
    assembler_state_input,
    project_prompt,
    restore_transaction,
    snapshot_transaction,
    strip_provider_content,
)
from src.core.messages import Attachment, Message, Role
from src.core.turns import AssistantTurn, Conversation, SetOperation, Summary, TurnId, UserTurn


def make_session() -> ChatSession:
    return ChatSession("Default", streaming=False)


class CurrentPromptCharacterizationTests(unittest.TestCase):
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
    def test_assembler_state_input_copies_current_json_state(self) -> None:
        conversation = Conversation()
        conversation.apply_patch((SetOperation("/story", {"chapter": 1}),))

        state_input = assembler_state_input(conversation)
        conversation.state["story"]["chapter"] = 2

        self.assertEqual(state_input.state, {"story": {"chapter": 1}})

    def test_assembler_context_accepts_recovered_fact_count(self) -> None:
        context = AssemblerStateContext(tuple(f"context-{index}" for index in range(9)))

        self.assertEqual(len(context.additions), 9)

    def test_assembler_context_rejects_blank_additions(self) -> None:
        with self.assertRaises(ContextContractError):
            AssemblerStateContext(("   ",))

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
            frontend_mod_expansion="",
            assembler_context=AssemblerStateContext(),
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
            frontend_mod_expansion="",
            assembler_context=AssemblerStateContext(),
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
        self.assertIs(conversation.raw_history[0].attachments[0], attachment)
        conversation.replace_raw_history(())

        self.assertEqual(transaction.raw_history[0].attachments, (attachment,))
        self.assertIs(transaction.raw_history[0].attachments[0], attachment)

    def test_transaction_snapshot_restores_facts(self) -> None:
        conversation = Conversation(lambda: TurnId("turn-1"))
        turn_id = conversation.append_user("USER")
        conversation.append_assistant(turn_id, "ASSISTANT")
        conversation.record_snapshot(turn_id, ("before",))
        transaction = snapshot_transaction(conversation)

        conversation.record_snapshot(turn_id, ("after",))
        restore_transaction(conversation, transaction)

        self.assertEqual(conversation.current_facts(), ("before",))

    def test_new_snapshot_without_facts_retains_previous_facts(self) -> None:
        turn_ids = iter((TurnId("turn-1"), TurnId("turn-2")))
        conversation = Conversation(turn_ids.__next__)
        first = conversation.append_user("FIRST")
        conversation.append_assistant(first, "REPLY")
        conversation.record_snapshot(first, ("persist",))
        second = conversation.append_user("SECOND")
        conversation.append_assistant(second, "REPLY")

        self.assertEqual(conversation.current_facts(), ("persist",))

    def test_strip_provider_content_removes_closed_and_open_hidden_templates(self) -> None:
        closed = 'keep<template id="hiddenContent-closed">secret</template>after'
        open_template = 'keep<template id="hiddenContent-open">secret'

        self.assertEqual(strip_provider_content(closed), "keepafter")
        self.assertEqual(strip_provider_content(open_template), "keep")
