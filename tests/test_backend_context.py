from __future__ import annotations

import unittest

from src.core.backend_context import BackendContext, FactUpdate
from src.core.messages import Message, Role
from src.core.turns import Conversation, Summary


class BackendContextTests(unittest.TestCase):
    def test_merge_facts_deduplicates_and_bounds_history(self) -> None:
        context = BackendContext()
        context.merge_facts(("first", "first", " second "))

        self.assertEqual(context.retrieved_facts, ("first", "second"))

    def test_merge_facts_preserves_long_distinct_facts(self) -> None:
        context = BackendContext()
        first = "x" * 1_000 + "first"
        second = "x" * 1_000 + "second"

        context.merge_facts((first, second))

        self.assertEqual(context.retrieved_facts, (first, second))

    def test_apply_fact_changes_preserves_omitted_facts_and_applies_crud(self) -> None:
        context = BackendContext(retrieved_facts=("keep", "rename", "remove"))

        context.apply_fact_changes(
            ("added",),
            (FactUpdate("rename", "renamed"),),
            ("remove",),
        )

        self.assertEqual(context.retrieved_facts, ("keep", "renamed", "added"))

    def test_apply_fact_changes_updates_deterministically_when_target_collides(self) -> None:
        context = BackendContext(retrieved_facts=("first", "second", "third"))

        context.apply_fact_changes((), (FactUpdate("first", "third"),), ())

        self.assertEqual(context.retrieved_facts, ("second", "third"))

    def test_update_keeps_recent_bounded_conversation_and_reply(self) -> None:
        context = BackendContext()
        messages = [Message(Role.USER, f"message-{index}") for index in range(40)]
        state = {"chapter": {"number": 1}}

        context.update(messages, state, "current reply")
        state["chapter"]["number"] = 2

        self.assertEqual(context.conversation_history[0]["content"], "message-8")
        self.assertEqual(context.conversation_history[-1]["content"], "message-39")
        self.assertEqual(context.state, {"chapter": {"number": 1}})
        self.assertEqual(context.current_reply, "current reply")

    def test_sync_includes_the_compacted_summary_and_staged_user(self) -> None:
        conversation = Conversation()
        turn_id = conversation.append_user("before")
        conversation.append_assistant(turn_id, "after")
        conversation.summary = Summary("summary")
        context = BackendContext()

        context.sync(conversation, current_user=Message(Role.USER, "current"))

        self.assertEqual(
            context.conversation_history,
            (
                {"role": "system", "content": "summary"},
                {"role": "user", "content": "before"},
                {"role": "assistant", "content": "after"},
                {"role": "user", "content": "current"},
            ),
        )

    def test_reset_clears_shared_context(self) -> None:
        context = BackendContext(
            conversation_history=({"role": "user", "content": "hello"},),
            state={"chapter": 1},
            retrieved_facts=("fact",),
            current_reply="reply",
        )

        context.reset()

        self.assertEqual(context.conversation_history, ())
        self.assertEqual(context.state, {})
        self.assertEqual(context.retrieved_facts, ())
        self.assertEqual(context.current_reply, "")
