import typing
from enum import Enum


class Message:
    class Role(Enum):
        USER = "user"
        ASSISTANT = "assistant"
        SYSTEM = "system"

    def __init__(self, role: Role, content: str):
        self.role = role
        self.content = content

    def __str__(self) -> str:
        return f"{self.role.value}: {self.content}"


class Bot:

    def message_to_dict(self, message: Message) -> typing.Dict:
        pass

    def chat(
        self,
        message: str,
        preamble: str = "",
        history: typing.Iterable[Message] = None,
    ) -> Message:
        pass

    def stream(
        self,
        message: str,
        preamble: str = "",
        history: typing.Iterable[Message] = None,
    ) -> typing.Generator[str, None, None]:
        pass
