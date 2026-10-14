from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NewType, TypeAlias
from uuid import uuid4

from typing_extensions import TypeAliasType

from src.core.messages import Attachment, Message, Role

TurnId = NewType("TurnId", str)
JsonValue = TypeAliasType(
    "JsonValue",
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"],
)
JsonObject: TypeAlias = dict[str, JsonValue]


class ContractError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class UserTurn:
    turn_id: TurnId
    content: str
    attachments: tuple[Attachment, ...] = ()


@dataclass(frozen=True, slots=True)
class AssistantTurn:
    turn_id: TurnId
    content: str


RawTurn: TypeAlias = UserTurn | AssistantTurn


def new_turn_id() -> TurnId:
    return TurnId(uuid4().hex)


class Conversation:
    def __init__(self, id_factory: Callable[[], TurnId] = new_turn_id) -> None:
        self._id_factory = id_factory
        self._raw_history: list[RawTurn] = []

    @property
    def raw_history(self) -> tuple[RawTurn, ...]:
        return tuple(self._raw_history)

    def replace_raw_history(self, records: Sequence[RawTurn]) -> None:
        self._raw_history = list(records)

    def messages(self) -> tuple[Message, ...]:
        return tuple(
            Message(
                Role.USER if isinstance(record, UserTurn) else Role.ASSISTANT,
                record.content,
                list(record.attachments) if isinstance(record, UserTurn) else [],
                {"turn_id": str(record.turn_id)},
            )
            for record in self._raw_history
        )

    def append_user(
        self, content: str, attachments: Sequence[Attachment] = ()
    ) -> TurnId:
        turn_id = self._id_factory()
        if any(record.turn_id == turn_id for record in self._raw_history):
            raise ContractError(f"duplicate turn id: {turn_id}")
        self._raw_history.append(UserTurn(turn_id, content, tuple(attachments)))
        return turn_id

    def append_assistant(self, turn_id: TurnId, content: str) -> None:
        previous = self._raw_history[-1] if self._raw_history else None
        if not isinstance(previous, UserTurn) or previous.turn_id != turn_id:
            raise ContractError("assistant turn must follow its matching user turn")
        self._raw_history.append(AssistantTurn(turn_id, content))

    def append_to_assistant(self, turn_id: TurnId, content: str) -> None:
        index = self._turn_index(turn_id, assistant_only=True)
        self._raw_history[index] = AssistantTurn(
            turn_id,
            self._raw_history[index].content + content,
        )

    def replace_assistant(self, turn_id: TurnId, content: str) -> None:
        index = self._turn_index(turn_id, assistant_only=True)
        self._raw_history[index] = AssistantTurn(turn_id, content)

    def truncate_from(self, turn_id: TurnId) -> None:
        index = self._turn_index(turn_id)
        del self._raw_history[index:]

    def truncate_after(self, turn_id: TurnId) -> None:
        history_index = self._turn_index(turn_id, assistant_only=True)
        del self._raw_history[history_index + 1 :]

    def clear(self) -> None:
        self._raw_history.clear()

    def _turn_index(self, turn_id: TurnId, assistant_only: bool = False) -> int:
        for index, record in enumerate(self._raw_history):
            if record.turn_id == turn_id and (
                not assistant_only or isinstance(record, AssistantTurn)
            ):
                return index
        raise ContractError(f"turn not found: {turn_id}")
