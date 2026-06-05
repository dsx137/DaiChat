import typing
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class Attachment:
    filename: str
    mime_type: str
    data: bytes

    @property
    def is_image(self) -> bool:
        return self.mime_type.startswith("image/")


class Message:
    class Role(Enum):
        USER = "user"
        ASSISTANT = "assistant"
        SYSTEM = "system"

    def __init__(
        self,
        role: Role,
        content: str,
        attachments: typing.Iterable[Attachment] = None,
    ):
        self.role = role
        self.content = content
        self.attachments = list(attachments or [])

    def __str__(self) -> str:
        return f"{self.role.value}: {self.content}"


class Bot:

    def message_to_dict(self, message: Message) -> typing.Dict:
        pass

    def chat(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
    ) -> Message:
        pass

    def stream(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
    ) -> typing.Generator[str, None, None]:
        pass
