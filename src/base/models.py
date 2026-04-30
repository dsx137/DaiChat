import typing
import openai
import cohere
from .api import Bot, Message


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
        system: str = "",
        history: typing.Iterable[Message] = None,
    ) -> Message:
        if history is None:
            history = []
        return Message(
            role=Message.Role.ASSISTANT,
            content=self.client.chat(
                message=message,
                preamble=system,
                model=self.model,
                max_tokens=self.max_tokens,
                chat_history=[self.message_to_dict(m) for m in history],
            ).text,
        )

    def stream(
        self, message, system="", history: typing.Iterable[Message] = None
    ) -> typing.Generator[str, None, None]:
        if history is None:
            history = []
        total = ""
        response = self.client.chat_stream(
            message=message,
            preamble=system,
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
        thinking_enabled: bool = False,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.thinking_enabled = thinking_enabled
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url if base_url else "https://api.openai.com/v1",
        )

    def _build_params(self, messages: list, *, stream: bool = False) -> dict:
        params: dict[str, typing.Any] = {
            "messages": messages,
            "model": self.model,
            "max_tokens": self.max_tokens,
        }
        if self.thinking_enabled:
            params["extra_body"] = {"thinking": {"type": "enabled"}}
        if stream:
            params["stream"] = True
        return params

    def message_to_dict(self, message: Message) -> typing.Dict:
        return {
            "role": message.role.value,
            "content": message.content,
        }

    def chat(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
    ) -> Message:
        if history is None:
            history = []
        messages = [
            self.message_to_dict(m)
            for m in ([Message(Message.Role.SYSTEM, system)] if system != "" else [])
            + history
            + [Message(Message.Role.USER, message)]
        ]
        try:
            completion = self.client.chat.completions.create(
                **self._build_params(messages),
            )
            content = (
                ""
                if not completion.choices
                else completion.choices[0].message.content or ""
            )
            final_content = content
            reasoning = (
                getattr(completion.choices[0].message, "reasoning_content", None)
                if completion.choices
                else None
            )
            if reasoning:
                content = f"<thinking>{reasoning}</thinking>{content}"
            if self.thinking_enabled and reasoning and not final_content:
                content += "\n\n⚠️ 模型只返回了思考内容，未返回最终回答。可以尝试提高 max_tokens 或重试。"
            return Message(role=Message.Role.ASSISTANT, content=content)
        except GeneratorExit:
            pass

    def stream(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
    ) -> typing.Generator[str, None, None]:
        if history is None:
            history = []
        try:
            messages = [
                self.message_to_dict(m)
                for m in (
                    [Message(Message.Role.SYSTEM, system)] if system != "" else []
                )
                + history
                + [Message(Message.Role.USER, message)]
            ]
            response = self.client.chat.completions.create(
                **self._build_params(messages, stream=True),
            )
            in_thinking = False
            has_content = False
            for stream_message in response:
                if not stream_message.choices:
                    continue
                delta = stream_message.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    if not in_thinking:
                        in_thinking = True
                        yield "<thinking>"
                    yield reasoning
                if delta.content is not None:
                    if in_thinking:
                        in_thinking = False
                        yield "</thinking>"
                    has_content = True
                    yield delta.content
            if in_thinking:
                yield "</thinking>"
            if self.thinking_enabled and not has_content:
                yield "\n\n⚠️ 模型只返回了思考内容，未返回最终回答。可以尝试提高 max_tokens 或重试。"
        except GeneratorExit:
            pass
