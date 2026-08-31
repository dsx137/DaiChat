from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TypedDict

from src.core.messages import Message, Role
from src.core.turns import Conversation, JsonObject, ModReference
from src.infrastructure.mods import ModCatalog

_MAX_HISTORY_MESSAGES = 32
_MAX_MESSAGE_CHARS = 4_000


class BackendHistoryEntry(TypedDict):
    role: str
    content: str


def _empty_catalog() -> ModCatalog:
    return ModCatalog((), {})


@dataclass(slots=True)
class BackendContext:
    conversation_history: tuple[BackendHistoryEntry, ...] = ()
    state: JsonObject = field(default_factory=dict)
    catalog: ModCatalog = field(default_factory=_empty_catalog)
    current_reply: str = ""

    def update(
        self,
        messages: Sequence[Message],
        state: JsonObject,
        current_reply: str = "",
    ) -> None:
        self.conversation_history = tuple(
            {
                "role": message.role.value,
                "content": message.content[-_MAX_MESSAGE_CHARS:],
            }
            for message in messages[-_MAX_HISTORY_MESSAGES:]
        )
        self.state = deepcopy(state)
        self.current_reply = current_reply[-_MAX_MESSAGE_CHARS:]

    def sync(
        self,
        conversation: Conversation,
        *,
        current_reply: str = "",
        current_user: Message | None = None,
        state: JsonObject | None = None,
    ) -> None:
        messages = list(conversation.messages())
        if current_user is not None:
            messages.append(current_user)
        if conversation.summary is not None:
            messages = [
                Message(Role.SYSTEM, conversation.summary.content),
                *messages[-(_MAX_HISTORY_MESSAGES - 1) :],
            ]
        self.update(
            messages,
            conversation.state if state is None else state,
            current_reply,
        )

    def restore_catalog(self, references: tuple[ModReference, ...] | None) -> None:
        self.catalog.restore(references)

    def reset(self, catalog: ModCatalog | None = None) -> None:
        if catalog is not None:
            self.catalog = catalog
        self.conversation_history = ()
        self.state = {}
        self.current_reply = ""
        self.catalog.restore(None)
