from __future__ import annotations

import json
import unittest
from dataclasses import dataclass
from datetime import datetime

from src.core.chat import ChatSession
from src.core.context import (
    BackendProjectionContext,
    CurrentUserInput,
    ProjectionInput,
    project_prompt,
    restore_transaction,
    snapshot_transaction,
    strip_provider_content,
)
from src.core.messages import Attachment, Message, Role
from src.core.turns import (
    AssistantTurn,
    Conversation,
    ModReference,
    SetOperation,
    Summary,
    TurnId,
    UserTurn,
)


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
            backend_context=BackendProjectionContext([], {}),
            timestamp=datetime(2026, 8, 21, 12, 34, 56),
        )

        projection = project_prompt(input)

        self.assertEqual(projection.system, 'SYSTEM\n\n{"mods":[],"state":{}}')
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
            backend_context=BackendProjectionContext([], {}),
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

    def test_project_prompt_exposes_mod_tree_and_state(self) -> None:
        mods = [
            {
                "name": "Root",
                "status": "loaded",
                "desc": "Root description",
                "info": "root info",
                "details": [
                    {
                        "name": "Child",
                        "status": "unloaded",
                        "desc": "Child description",
                        "info": "UNLOADED",
                        "details": "UNLOADED",
                    }
                ],
            }
        ]
        projection = project_prompt(
            ProjectionInput(
                conversation=Conversation(),
                preset="",
                default_nickname="Default",
                current_user=CurrentUserInput("CURRENT"),
                frontend_mod_expansion="",
                backend_context=BackendProjectionContext(mods, {"scene": {"location": "dock"}}),
                timestamp=datetime(2026, 8, 21, 12, 34, 56),
            )
        )

        payload = json.loads(projection.system)
        self.assertEqual(payload["mods"], mods)
        self.assertEqual(payload["state"], {"scene": {"location": "dock"}})

    def test_transaction_snapshot_restores_mod_references(self) -> None:
        conversation = Conversation(lambda: TurnId("turn-1"))
        turn_id = conversation.append_user("USER")
        conversation.append_assistant(turn_id, "ASSISTANT")
        before = (ModReference("Root", ("Child",)),)
        conversation.record_snapshot(turn_id, before)
        transaction = snapshot_transaction(conversation)

        conversation.record_snapshot(turn_id, (ModReference("Other"),))
        restore_transaction(conversation, transaction)

        self.assertEqual(conversation.current_mods(), before)

    def test_new_snapshot_without_mods_retains_previous_loaded_paths(self) -> None:
        turn_ids = iter((TurnId("turn-1"), TurnId("turn-2")))
        conversation = Conversation(turn_ids.__next__)
        first = conversation.append_user("FIRST")
        conversation.append_assistant(first, "REPLY")
        loaded = (ModReference("Root"),)
        conversation.record_snapshot(first, loaded)
        second = conversation.append_user("SECOND")
        conversation.append_assistant(second, "REPLY")

        self.assertEqual(conversation.current_mods(), loaded)

    def test_strip_provider_content_removes_closed_and_open_hidden_templates(self) -> None:
        closed = 'keep<template id="hiddenContent-closed">secret</template>after'
        open_template = 'keep<template id="hiddenContent-open">secret'

        self.assertEqual(strip_provider_content(closed), "keepafter")
        self.assertEqual(strip_provider_content(open_template), "keep")
