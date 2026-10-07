from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import anyio

from src.core.chat import ChatSession
from src.ui import chat as ui
from src.ui import handlers


class CommandHandlerTests(unittest.TestCase):
    def test_back_removes_durable_user_only_attempt(self) -> None:
        session = ChatSession("Tester", streaming=False)
        turn_id = session.conversation.append_user("valid prompt")
        session.conversation.append_assistant(turn_id, "valid reply")
        session.conversation.append_user("failed prompt")
        valid_user = ui.MessageBlock(SimpleNamespace(remove=AsyncMock()))
        valid_reply = ui.MessageBlock(SimpleNamespace(remove=AsyncMock()))
        failed_user = ui.MessageBlock(SimpleNamespace(remove=AsyncMock()))
        message_blocks = [valid_user, valid_reply, failed_user]
        session_values = {"session": session, "message_blocks": message_blocks}
        user_session = MagicMock()
        user_session.get.side_effect = lambda key, default=None: session_values.get(
            key, default
        )
        user_session.set.side_effect = session_values.__setitem__
        command = SimpleNamespace(remove=AsyncMock())

        with (
            patch.object(handlers.cl, "user_session", user_session),
            patch.object(handlers.ui, "toast", AsyncMock()),
        ):
            anyio.run(handlers._handle_command, command, "/back")

        self.assertEqual(
            [
                (message.role.value, message.content)
                for message in session.conversation.messages()
            ],
            [("user", "valid prompt"), ("assistant", "valid reply")],
        )
        self.assertEqual(message_blocks, [valid_user, valid_reply])
        failed_user.message.remove.assert_awaited_once_with()
        command.remove.assert_awaited_once_with()

    def test_reply_adds_assistant_block_for_user_only_attempt(self) -> None:
        session = ChatSession("Tester", streaming=False)
        turn_id = session.conversation.append_user("failed prompt")
        user_block = ui.MessageBlock(
            SimpleNamespace(id="failed-user", remove=AsyncMock())
        )
        message_blocks = [user_block]
        session_values = {"session": session, "message_blocks": message_blocks}
        user_session = MagicMock()
        user_session.get.side_effect = lambda key, default=None: session_values.get(
            key, default
        )
        user_session.set.side_effect = session_values.__setitem__
        command = SimpleNamespace(remove=AsyncMock())
        reply_message = SimpleNamespace(
            content="manual reply",
            send=AsyncMock(),
            update=AsyncMock(),
            remove=AsyncMock(),
            actions=[],
            parent_id="reply-command",
        )

        with (
            patch.object(handlers.cl, "user_session", user_session),
            patch.object(handlers.cl, "Message", return_value=reply_message),
            patch.object(handlers.ui, "toast", AsyncMock()),
            patch.object(handlers.ui, "set_reply_actions", AsyncMock()) as set_actions,
        ):
            anyio.run(handlers._handle_command, command, "/reply manual reply")

        self.assertEqual(
            [(message.role.value, message.content) for message in session.conversation.messages()],
            [("user", "failed prompt"), ("assistant", "manual reply")],
        )
        self.assertEqual(session.conversation.raw_history[-1].turn_id, turn_id)
        self.assertEqual(message_blocks[-1].message, reply_message)
        self.assertEqual(reply_message.parent_id, "failed-user")
        reply_message.send.assert_awaited_once_with()
        set_actions.assert_awaited_once_with(message_blocks[-1])
