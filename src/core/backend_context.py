from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field

from src.core.messages import Message, Role
from src.core.turns import Conversation

_MAX_HISTORY_MESSAGES = 32
_MAX_MESSAGE_CHARS = 4_000


@dataclass(frozen=True, slots=True)
class FactUpdate:
    old: str
    new: str


@dataclass(slots=True)
class BackendContext:
    conversation_history: tuple[dict[str, str], ...] = ()
    state: dict[str, object] = field(default_factory=dict)
    retrieved_facts: tuple[str, ...] = ()
    current_reply: str = ""

    def update(
        self,
        messages: Sequence[Message],
        state: dict[str, object],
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
        state: dict[str, object] | None = None,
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

    def merge_facts(self, facts: Sequence[str]) -> None:
        self.replace_facts((*self.retrieved_facts, *facts))

    def replace_facts(self, facts: Sequence[str]) -> None:
        self.retrieved_facts = tuple(
            dict.fromkeys(fact.strip() for fact in facts if fact.strip())
        )

    def apply_fact_changes(
        self,
        additions: Sequence[str] = (),
        updates: Sequence[FactUpdate] = (),
        deletions: Sequence[str] = (),
    ) -> None:
        facts = list(self.retrieved_facts)
        for update in updates:
            old = update.old.strip()
            new = update.new.strip()
            if not old or not new:
                continue
            try:
                index = facts.index(old)
            except ValueError:
                continue
            if new in facts and facts.index(new) != index:
                facts.pop(index)
            else:
                facts[index] = new
        for deletion in deletions:
            fact = deletion.strip()
            if fact:
                facts = [current for current in facts if current != fact]
        facts.extend(addition.strip() for addition in additions if addition.strip())
        self.replace_facts(facts)

    def reset(self) -> None:
        self.conversation_history = ()
        self.state = {}
        self.retrieved_facts = ()
        self.current_reply = ""
