from __future__ import annotations

import unittest
from copy import deepcopy

from src.core.backend_context import BackendContext
from src.core.messages import Message, Role
from src.core.turns import Conversation, ModReference, Summary
from src.infrastructure.mods import BackendEntry, ModCatalog, ModPart


class BackendContextTests(unittest.TestCase):
    def test_catalog_is_the_only_mod_state_and_reset_restores_its_roots(self) -> None:
        catalog = _catalog()
        context = BackendContext(catalog=catalog)

        catalog.load("Root", path=("Child",))
        context.reset()

        self.assertIs(context.catalog, catalog)
        self.assertFalse(hasattr(context, "mods"))
        self.assertEqual(context.catalog.loaded_references, (ModReference("Root"),))

    def test_context_copy_preserves_catalog_references_independently(self) -> None:
        catalog = _catalog()
        context = BackendContext(catalog=catalog)
        catalog.load("Root", path=("Child",))

        copied = deepcopy(context)
        copied.reset()

        self.assertIsNot(copied.catalog, catalog)
        self.assertEqual(
            context.catalog.loaded_references,
            (ModReference("Root"), ModReference("Root", ("Child",))),
        )
        self.assertEqual(copied.catalog.loaded_references, (ModReference("Root"),))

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
        catalog = _catalog()
        context = BackendContext(
            conversation_history=({"role": "user", "content": "hello"},),
            state={"chapter": 1},
            current_reply="reply",
            catalog=catalog,
        )

        context.reset()

        self.assertEqual(context.conversation_history, ())
        self.assertEqual(context.state, {})
        self.assertEqual(context.catalog.loaded_references, (ModReference("Root"),))
        self.assertEqual(context.current_reply, "")


def _catalog() -> ModCatalog:
    return ModCatalog(
        (BackendEntry("Root", "Root", "Root description"),),
        {
            "Root": ModPart(
                name="Root",
                desc="Root description",
                info="root info",
                details=(
                    ModPart(name="Child", desc="Child description", info="child info"),
                ),
            )
        },
    )
