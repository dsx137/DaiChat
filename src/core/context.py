from __future__ import annotations

import re
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from src.core.messages import Attachment, Message, Role
from src.core.turns import (
    AssistantTurn,
    Conversation,
    JsonObject,
    PostTurnSnapshot,
    RawTurn,
    Summary,
    TurnId,
    UserTurn,
)
from src.infrastructure.mods import replace_placeholder

_HIDDEN: Final = re.compile(
    r'<template\s+id\s*=\s*"hiddenContent-[^"]*"[^>]*>[\s\S]*?(</template>|$)'
)
_THINKING: Final = re.compile(r"<thinking>[\s\S]*?(</thinking>|$)")
_PRESET: Final = re.compile(r"(?m)(^|\n\n)(system|user|user_send|assistant|nickname)\s*:")


@dataclass(frozen=True, slots=True)
class ContextContractError(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class CurrentUserInput:
    content: str
    attachments: tuple[Attachment, ...] = ()


@dataclass(frozen=True, slots=True)
class AssemblerStateInput:
    state: JsonObject


@dataclass(frozen=True, slots=True)
class AssemblerStateContext:
    additions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any(not addition.strip() for addition in self.additions):
            raise ContextContractError("assembler context additions must be non-empty")


@dataclass(frozen=True, slots=True)
class ProjectionInput:
    conversation: Conversation
    preset: str
    default_nickname: str
    current_user: CurrentUserInput
    frontend_mod_expansion: str
    assembler_context: AssemblerStateContext
    timestamp: datetime


@dataclass(frozen=True, slots=True)
class PromptProjection:
    system: str
    history: tuple[Message, ...]
    current: Message

    @property
    def messages(self) -> tuple[Message, ...]:
        system = (Message(Role.SYSTEM, self.system),) if self.system else ()
        return system + self.history + (self.current,)


@dataclass(frozen=True, slots=True)
class TransactionSnapshot:
    raw_history: tuple[RawTurn, ...]
    summary: Summary | None
    compacted_boundary_state: JsonObject | None
    compacted_boundary_facts: tuple[str, ...]
    state: JsonObject
    snapshots: tuple[PostTurnSnapshot, ...]


@dataclass(frozen=True, slots=True)
class _ParsedPreset:
    system: str
    messages: tuple[Message, ...]
    user_template: str
    nickname: str


def assembler_state_input(conversation: Conversation) -> AssemblerStateInput:
    return AssemblerStateInput(deepcopy(conversation.state))


def parse_preset(text: str, default_nickname: str) -> _ParsedPreset:
    system = ""
    messages: list[Message] = []
    user_template = "{prompt}"
    nickname = default_nickname
    sections = list(_PRESET.finditer(text))
    for index, section in enumerate(sections):
        end = sections[index + 1].start() if index + 1 < len(sections) else len(text)
        content = strip_provider_content(text[section.end() : end].strip())
        match section.group(2):
            case "system":
                system = content
            case "user":
                messages.append(Message(Role.USER, content))
            case "assistant":
                messages.append(Message(Role.ASSISTANT, content))
            case "user_send":
                user_template = content
            case "nickname":
                nickname = content
            case unreachable:
                raise AssertionError(f"Unknown preset section: {unreachable}")
    return _ParsedPreset(system, tuple(messages), user_template, nickname)


def project_prompt(input: ProjectionInput) -> PromptProjection:
    date_str = input.timestamp.strftime("%Y-%m-%d %H:%M:%S")
    temp_preset = parse_preset(input.preset, input.default_nickname)
    mod_placeholders = {"date": date_str, "nickname": temp_preset.nickname}
    expanded_mods = replace_placeholder(input.frontend_mod_expansion, mod_placeholders)
    expanded_preset = input.preset.replace("{mod}", expanded_mods)
    preset = parse_preset(expanded_preset, input.default_nickname)
    system = preset.system
    if input.assembler_context.additions:
        system = "\n\n".join((system, "\n".join(input.assembler_context.additions))).strip()
    history = list(preset.messages)
    if input.conversation.summary is not None:
        history.append(
            Message(Role.SYSTEM, strip_provider_content(input.conversation.summary.content))
        )
    history.extend(_retained_history(input.conversation.raw_history))
    current = Message(
        Role.USER,
        _apply_user_template(
            preset.user_template,
            input.current_user.content,
            input.timestamp,
            preset.nickname,
        ),
        list(input.current_user.attachments),
    )
    return PromptProjection(system, tuple(history), current)


def snapshot_transaction(
    conversation: Conversation,
) -> TransactionSnapshot:
    return TransactionSnapshot(
        raw_history=_copy_raw_history(conversation.raw_history),
        summary=deepcopy(conversation.summary),
        compacted_boundary_state=deepcopy(conversation.compacted_boundary_state),
        compacted_boundary_facts=conversation.compacted_boundary_facts,
        state=deepcopy(conversation.state),
        snapshots=deepcopy(tuple(conversation.snapshots)),
    )


def restore_transaction(conversation: Conversation, snapshot: TransactionSnapshot) -> None:
    conversation.replace_raw_history(_copy_raw_history(snapshot.raw_history))
    conversation.summary = deepcopy(snapshot.summary)
    conversation.compacted_boundary_state = deepcopy(snapshot.compacted_boundary_state)
    conversation.compacted_boundary_facts = snapshot.compacted_boundary_facts
    conversation.state = deepcopy(snapshot.state)
    conversation.snapshots = list(deepcopy(snapshot.snapshots))


def strip_provider_content(content: str) -> str:
    return _THINKING.sub("", _HIDDEN.sub("", content)).strip()


def _apply_user_template(
    template: str,
    prompt: str,
    timestamp: datetime,
    nickname: str,
) -> str:
    return replace_placeholder(
        template,
        {
            "prompt": prompt,
            "date": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "nickname": nickname,
        },
    )


def _retained_history(records: Sequence[RawTurn]) -> tuple[Message, ...]:
    messages: list[Message] = []
    for record in _validated_raw_history(records):
        match record:
            case UserTurn(content=content, attachments=attachments):
                messages.append(
                    Message(Role.USER, strip_provider_content(content), list(attachments))
                )
            case AssistantTurn(content=content):
                messages.append(Message(Role.ASSISTANT, strip_provider_content(content)))
            case unreachable:
                raise AssertionError(f"Unknown raw record: {unreachable}")
    return tuple(messages)


def _validated_raw_history(records: Sequence[RawTurn]) -> tuple[RawTurn, ...]:
    validated: list[RawTurn] = []
    for record in records:
        match record:
            case UserTurn() | AssistantTurn():
                validated.append(record)
            case _:
                raise ContextContractError("raw history can contain only narrative turns")
    return tuple(validated)


def _copy_raw_history(records: Sequence[RawTurn]) -> tuple[RawTurn, ...]:
    copied: list[RawTurn] = []
    for record in _validated_raw_history(records):
        match record:
            case UserTurn(turn_id=turn_id, content=content, attachments=attachments):
                copied.append(UserTurn(turn_id, content, attachments))
            case AssistantTurn(turn_id=turn_id, content=content):
                copied.append(AssistantTurn(turn_id, content))
            case unreachable:
                raise AssertionError(f"Unknown raw record: {unreachable}")
    return tuple(copied)
