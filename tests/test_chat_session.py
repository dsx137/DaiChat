from __future__ import annotations

import unittest

import anyio

from src.core.chat import ChatSession


class ChatSessionTests(unittest.TestCase):
    def test_clear_history_removes_conversation_records(self) -> None:
        session = ChatSession("Tester", streaming=False)
        turn_id = session.conversation.append_user("hello")
        session.conversation.append_assistant(turn_id, "reply")

        anyio.run(session.clear_history)

        self.assertEqual(session.conversation.raw_history, ())
