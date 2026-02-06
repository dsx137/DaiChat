import typing
import openai
import cohere
from .api import Bot, Message

fine = {
    "temperature": 0.85,
    "frequency_penalty": 0.25,
    "presence_penalty": 0.20,
}


class Cohere(Bot):

    role_map = {
        Message.Role.USER: "USER",
        Message.Role.ASSISTANT: "CHATBOT",
    }

    def __init__(
        self,
        api_key: str,
        model: str = "command-r-plus-08-2024",
        max_tokens: int = 65536,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.client = cohere.Client(api_key=api_key)

    def message_to_dict(self, message: Message) -> typing.Dict:
        return {
            "role": self.role_map[message.role],
            "text": message.content,
        }

    def chat(
        self,
        message: str,
        preamble: str = "",
        history: typing.Iterable[Message] = None,
    ) -> Message:
        if history is None:
            history = []
        return Message(
            role=Message.Role.ASSISTANT,
            content=self.client.chat(
                message=message,
                preamble=preamble,
                model=self.model,
                max_tokens=self.max_tokens,
                chat_history=[self.message_to_dict(m) for m in history],
            ).text,
        )

    def stream(
        self, message, preamble="", history: typing.Iterable[Message] = None
    ) -> typing.Generator[str, None, None]:
        if history is None:
            history = []
        total = ""
        response = self.client.chat_stream(
            message=message,
            preamble=preamble,
            model=self.model,
            max_tokens=self.max_tokens,
            chat_history=[self.message_to_dict(m) for m in history],
        )
        try:
            for stream_message in response:
                if stream_message.event_type == "text-generation":
                    yield stream_message.text
                    total += stream_message.text
                elif stream_message.event_type == "stream-end":
                    pass
                elif stream_message.event_type == "stream-start":
                    pass
        except GeneratorExit:
            pass


class OpenAI(Bot):

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 65536,
        base_url: str = "",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url if base_url else "https://api.openai.com/v1",
        )

    def message_to_dict(self, message: Message) -> typing.Dict:
        return {
            "role": message.role.value,
            "content": message.content,
        }

    def chat(
        self,
        message: str,
        preamble: str = "",
        history: typing.Iterable[Message] = None,
    ) -> Message:
        if history is None:
            history = []
        messages = [
            self.message_to_dict(m)
            for m in (
                [Message(Message.Role.SYSTEM, preamble)] if preamble != "" else []
            )
            + history
            + [Message(Message.Role.USER, message)]
        ]
        try:
            completion = self.client.chat.completions.create(
                **fine,
                messages=messages,
                model=self.model,
                max_tokens=self.max_tokens,
            )
            return Message(
                role=Message.Role.ASSISTANT,
                content=(
                    ""
                    if not completion.choices
                    else completion.choices[0].message.content
                ),
            )
        except GeneratorExit:
            pass

    def stream(
        self,
        message: str,
        preamble: str = "",
        history: typing.Iterable[Message] = None,
    ) -> typing.Generator[str, None, None]:
        if history is None:
            history = []
        total = ""
        try:
            messages = [
                self.message_to_dict(m)
                for m in (
                    [Message(Message.Role.SYSTEM, preamble)] if preamble != "" else []
                )
                + history
                + [Message(Message.Role.USER, message)]
            ]
            response = self.client.chat.completions.create(
                **fine,
                messages=messages,
                model=self.model,
                max_tokens=self.max_tokens,
                stream=True,
            )
            for stream_message in response:
                if stream_message.choices:
                    if stream_message.choices[0].delta.content is not None:
                        yield stream_message.choices[0].delta.content
                        total += stream_message.choices[0].delta.content
        except GeneratorExit:
            pass
