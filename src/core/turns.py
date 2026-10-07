from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Literal, NewType, TypeAlias, assert_never
from uuid import uuid4

from typing_extensions import TypeAliasType

from src.core.messages import Attachment, Message, Role

TurnId = NewType("TurnId", str)
JsonValue = TypeAliasType(
    "JsonValue",
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"],
)
JsonObject: TypeAlias = dict[str, JsonValue]
_INVALID_POINTER_ESCAPE = re.compile(r"~(?:[^01]|$)")


class ContractError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ModReference:
    backend_id: str
    path: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Summary:
    content: str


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


@dataclass(frozen=True, slots=True)
class PostTurnSnapshot:
    turn_id: TurnId
    state: JsonObject
    mods: tuple[ModReference, ...] = ()


@dataclass(frozen=True, slots=True)
class SetOperation:
    path: str
    value: JsonValue
    op: Literal["set"] = "set"


@dataclass(frozen=True, slots=True)
class MergeOperation:
    path: str
    value: JsonObject
    op: Literal["merge"] = "merge"


@dataclass(frozen=True, slots=True)
class DeleteOperation:
    path: str
    op: Literal["delete"] = "delete"


PatchOperation: TypeAlias = SetOperation | MergeOperation | DeleteOperation


def new_turn_id() -> TurnId:
    return TurnId(uuid4().hex)


def _pointer_tokens(path: str) -> tuple[str, ...]:
    if type(path) is not str:
        raise ContractError("JSON Pointer path must be a string")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise ContractError("JSON Pointer must be empty or start with '/'")
    if _INVALID_POINTER_ESCAPE.search(path):
        raise ContractError(f"invalid JSON Pointer escape in {path!r}")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in path[1:].split("/")
    )


def _validate_json(value: JsonValue) -> None:
    match value:
        case None | str() | bool() | int():
            return
        case float() if isfinite(value):
            return
        case float():
            raise ContractError("JSON numbers must be finite")
        case list():
            for item in value:
                _validate_json(item)
        case dict():
            if any(type(key) is not str for key in value):
                raise ContractError("JSON object keys must be strings")
            for item in value.values():
                _validate_json(item)
        case unreachable:
            assert_never(unreachable)


def _validate_operation(operation: PatchOperation) -> None:
    match operation:
        case SetOperation(path=path, value=value, op=op):
            if op != "set" or not _pointer_tokens(path):
                raise ContractError("set requires a non-root JSON Pointer")
            _validate_json(value)
        case MergeOperation(path=path, value=value, op=op):
            if op != "merge":
                raise ContractError("merge operation discriminator is invalid")
            _pointer_tokens(path)
            if type(value) is not dict:
                raise ContractError("merge value must be a JSON object")
            _validate_json(value)
        case DeleteOperation(path=path, op=op):
            if op != "delete" or not _pointer_tokens(path):
                raise ContractError("delete requires a non-root JSON Pointer")
        case unreachable:
            assert_never(unreachable)


def _parent(
    state: JsonObject,
    tokens: tuple[str, ...],
    create: bool,
) -> tuple[JsonObject, str] | None:
    current: JsonValue = state
    for token in tokens[:-1]:
        if not isinstance(current, dict):
            raise ContractError("JSON Pointer traverses a non-object value")
        if token not in current:
            if not create:
                return None
            current[token] = {}
        current = current[token]
    if not isinstance(current, dict):
        raise ContractError("JSON Pointer parent is not an object")
    return current, tokens[-1]


def _merge(target: JsonObject, update: JsonObject) -> None:
    for key, value in update.items():
        existing = target.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            _merge(existing, value)
        else:
            target[key] = deepcopy(value)


def _apply_operation(state: JsonObject, operation: PatchOperation) -> None:
    match operation:
        case SetOperation(path=path, value=value):
            located = _parent(state, _pointer_tokens(path), True)
            if located is None:
                raise ContractError(f"set target {path!r} is missing")
            parent, token = located
            parent[token] = deepcopy(value)
        case MergeOperation(path=path, value=value):
            tokens = _pointer_tokens(path)
            if not tokens:
                _merge(state, value)
                return
            located = _parent(state, tokens, True)
            if located is None:
                raise ContractError(f"merge target {path!r} is missing")
            parent, token = located
            if token not in parent:
                parent[token] = deepcopy(value)
                return
            target = parent[token]
            if not isinstance(target, dict):
                raise ContractError(f"merge target {path!r} is not an object")
            _merge(target, value)
        case DeleteOperation(path=path):
            located = _parent(state, _pointer_tokens(path), False)
            if located is None:
                return
            parent, token = located
            parent.pop(token, None)
        case unreachable:
            assert_never(unreachable)


def apply_patch(
    state: JsonObject,
    operations: Sequence[PatchOperation],
) -> JsonObject:
    if type(state) is not dict:
        raise ContractError("conversation state must be a JSON object")
    _validate_json(state)
    ordered = tuple(operations)
    for operation in ordered:
        _validate_operation(operation)
    patched = deepcopy(state)
    for operation in ordered:
        _apply_operation(patched, operation)
    return patched


class Conversation:
    def __init__(self, id_factory: Callable[[], TurnId] = new_turn_id) -> None:
        self._id_factory = id_factory
        self._raw_history: list[RawTurn] = []
        self.summary: Summary | None = None
        self.compacted_boundary_state: JsonObject | None = None
        self.compacted_boundary_mods: tuple[ModReference, ...] | None = None
        self.state: JsonObject = {}
        self.snapshots: list[PostTurnSnapshot] = []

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
        self.record_snapshot(turn_id)

    def append_to_assistant(self, turn_id: TurnId, content: str) -> None:
        index = self._turn_index(turn_id, assistant_only=True)
        self._raw_history[index] = AssistantTurn(
            turn_id,
            self._raw_history[index].content + content,
        )

    def replace_assistant(self, turn_id: TurnId, content: str) -> None:
        index = self._turn_index(turn_id, assistant_only=True)
        self._raw_history[index] = AssistantTurn(turn_id, content)

    def apply_patch(self, operations: Sequence[PatchOperation]) -> None:
        self.state = apply_patch(self.state, operations)

    def record_snapshot(
        self, turn_id: TurnId, mods: Sequence[ModReference] | None = None
    ) -> None:
        self._turn_index(turn_id, assistant_only=True)
        snapshot_mods = tuple(mods) if mods is not None else (self.current_mods() or ())
        for index, current in enumerate(self.snapshots):
            if current.turn_id == turn_id:
                self.snapshots[index] = PostTurnSnapshot(
                    turn_id,
                    deepcopy(self.state),
                    current.mods if mods is None else snapshot_mods,
                )
                return
        self.snapshots.append(
            PostTurnSnapshot(turn_id, deepcopy(self.state), snapshot_mods)
        )

    def current_mods(self) -> tuple[ModReference, ...] | None:
        return self.snapshots[-1].mods if self.snapshots else self.compacted_boundary_mods

    def truncate_from(self, turn_id: TurnId) -> None:
        index = self._turn_index(turn_id)
        restored = self._state_before(turn_id)
        retained = {record.turn_id for record in self._raw_history[:index]}
        del self._raw_history[index:]
        self.snapshots = [
            snapshot for snapshot in self.snapshots if snapshot.turn_id in retained
        ]
        self.state = restored

    def truncate_after(self, turn_id: TurnId) -> None:
        history_index = self._turn_index(turn_id, assistant_only=True)
        snapshot_index = self._snapshot_index(turn_id)
        del self._raw_history[history_index + 1 :]
        del self.snapshots[snapshot_index + 1 :]
        self.state = deepcopy(self.snapshots[snapshot_index].state)

    def clear(self) -> None:
        self._raw_history.clear()
        self.summary = None
        self.compacted_boundary_state = None
        self.compacted_boundary_mods = None
        self.state = {}
        self.snapshots.clear()

    def validated_complete_turns(self) -> tuple[tuple[UserTurn, AssistantTurn], ...]:
        complete_turns: list[tuple[UserTurn, AssistantTurn]] = []
        turn_ids: set[TurnId] = set()
        index = 0
        while index < len(self._raw_history):
            match self._raw_history[index]:
                case UserTurn(turn_id=turn_id) as user_turn:
                    if turn_id in turn_ids:
                        raise ContractError("duplicate turn id")
                    turn_ids.add(turn_id)
                    following = (
                        self._raw_history[index + 1]
                        if index + 1 < len(self._raw_history)
                        else None
                    )
                    match following:
                        case AssistantTurn(turn_id=assistant_turn_id) as assistant_turn if assistant_turn_id == turn_id:
                            complete_turns.append((user_turn, assistant_turn))
                            index += 2
                        case UserTurn() | None:
                            index += 1
                        case AssistantTurn():
                            raise ContractError(
                                "assistant turn must follow its matching user turn"
                            )
                        case unreachable:
                            assert_never(unreachable)
                case AssistantTurn():
                    raise ContractError("raw history must begin with a user turn")
                case unreachable:
                    assert_never(unreachable)
        assistant_turn_ids = tuple(
            assistant_turn.turn_id for _, assistant_turn in complete_turns
        )
        snapshot_turn_ids = tuple(snapshot.turn_id for snapshot in self.snapshots)
        if snapshot_turn_ids != assistant_turn_ids:
            raise ContractError("snapshots must match complete assistant turns")
        return tuple(complete_turns)

    def state_before(self, turn_id: TurnId) -> JsonObject:
        return self._state_before(turn_id)

    def _turn_index(self, turn_id: TurnId, assistant_only: bool = False) -> int:
        for index, record in enumerate(self._raw_history):
            if record.turn_id == turn_id and (
                not assistant_only or isinstance(record, AssistantTurn)
            ):
                return index
        raise ContractError(f"turn not found: {turn_id}")

    def _snapshot_index(self, turn_id: TurnId) -> int:
        for index, snapshot in enumerate(self.snapshots):
            if snapshot.turn_id == turn_id:
                return index
        raise ContractError(f"snapshot not found: {turn_id}")

    def _state_before(self, turn_id: TurnId) -> JsonObject:
        turn_index = self._turn_index(turn_id)
        for record in reversed(self._raw_history[:turn_index]):
            if isinstance(record, AssistantTurn):
                index = self._snapshot_index(record.turn_id)
                return deepcopy(self.snapshots[index].state)
        if self.compacted_boundary_state is not None:
            return deepcopy(self.compacted_boundary_state)
        return {}
