from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from src.core.messages import Attachment, Message, Role
from src.core.turns import (
    AssistantTurn,
    Conversation,
    RawTurn,
    TurnId,
    UserTurn,
)
from src.core.text import replace_placeholder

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
class ProjectionInput:
    conversation: Conversation
    preset: str
    default_nickname: str
    current_user: CurrentUserInput
    timestamp: datetime
    frontend_mod_expansion: str = ""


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


@dataclass(frozen=True, slots=True)
class _ParsedPreset:
    system: str
    messages: tuple[Message, ...]
    user_template: str
    nickname: str


def parse_preset(
    text: str, default_nickname: str, *, strip_content: bool = True
) -> _ParsedPreset:
    system = ""
    messages: list[Message] = []
    user_template = "{prompt}"
    nickname = default_nickname
    sections = list(_PRESET.finditer(text))
    for index, section in enumerate(sections):
        end = sections[index + 1].start() if index + 1 < len(sections) else len(text)
        content = text[section.end() : end].strip()
        if strip_content:
            content = strip_provider_content(content)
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
    expanded_preset = input.preset.replace("{mod}", input.frontend_mod_expansion)
    preset = parse_preset(expanded_preset, input.default_nickname)
    system = preset.system
    history = list(preset.messages)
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
    )


def restore_transaction(conversation: Conversation, snapshot: TransactionSnapshot) -> None:
    conversation.replace_raw_history(_copy_raw_history(snapshot.raw_history))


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
