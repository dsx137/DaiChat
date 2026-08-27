from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypedDict


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass(frozen=True, slots=True)
class Attachment:
    filename: str
    mime_type: str
    data: bytes

    @property
    def is_image(self) -> bool:
        return self.mime_type.startswith("image/")


class MessageMetadata(TypedDict, total=False):
    turn_id: str


@dataclass(slots=True)
class Message:
    role: Role
    content: str
    attachments: list[Attachment] = field(default_factory=list)
    metadata: MessageMetadata = field(default_factory=MessageMetadata)
