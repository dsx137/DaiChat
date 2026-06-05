import base64
import typing

from google import genai
from google.genai import types
import openai
from .api import Attachment, Bot, Message


CHANNELS = ["openai", "gemini"]
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_API_VERSIONS = ("/v1beta", "/v1alpha", "/v1")


def _normalize_gemini_sdk_base_url(base_url: str) -> tuple[str, str | None]:
    normalized = base_url.rstrip("/")
    lowered = normalized.lower()
    for version in GEMINI_API_VERSIONS:
        if lowered.endswith(version):
            return normalized[: -len(version)].rstrip("/"), version.removeprefix("/")
    return normalized, None


class Gemini(Bot):

    role_map = {
        Message.Role.USER: "user",
        Message.Role.ASSISTANT: "model",
    }

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        max_tokens: int = 65536,
        base_url: str = "",
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.base_url = (base_url or GEMINI_DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        http_options = types.HttpOptions(timeout=int(timeout * 1000))
        if base_url:
            sdk_base_url, api_version = _normalize_gemini_sdk_base_url(self.base_url)
            http_options = types.HttpOptions(
                baseUrl=sdk_base_url,
                apiVersion=api_version,
                headers={"x-goog-api-key": api_key},
                timeout=int(timeout * 1000),
            )
        self.client = genai.Client(
            api_key=api_key,
            http_options=http_options,
        )

    def message_to_dict(self, message: Message) -> typing.Dict:
        if message.role == Message.Role.SYSTEM:
            return {"parts": [{"text": message.content}]}
        return {
            "role": self.role_map[message.role],
            "parts": [{"text": message.content}],
        }

    def _parts_from_text_and_attachments(
        self,
        text: str,
        attachments: typing.Iterable[Attachment] = None,
    ) -> list[types.Part]:
        parts = [types.Part(text=text)] if text else []
        parts.extend(
            types.Part(
                inlineData=types.Blob(
                    data=attachment.data,
                    mimeType=attachment.mime_type,
                )
            )
            for attachment in attachments or []
            if attachment.is_image
        )
        if not parts:
            parts.append(types.Part(text=""))
        return parts

    def _content_from_message(self, message: Message) -> types.Content:
        return types.Content(
            role=self.role_map[message.role],
            parts=self._parts_from_text_and_attachments(
                message.content,
                message.attachments,
            ),
        )

    def _build_request(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
    ) -> tuple[list[types.Content], types.GenerateContentConfig]:
        if history is None:
            history = []
        history_list = list(history)
        system_parts = [system] if system else []
        system_parts.extend(
            m.content for m in history_list if m.role == Message.Role.SYSTEM and m.content
        )
        contents = [
            self._content_from_message(m)
            for m in history_list
            if m.role in self.role_map and (m.content or m.attachments)
        ]
        contents.append(
            types.Content(
                role=self.role_map[Message.Role.USER],
                parts=self._parts_from_text_and_attachments(message, attachments),
            )
        )

        config_params: dict[str, typing.Any] = {"maxOutputTokens": self.max_tokens}
        if system_parts:
            config_params["systemInstruction"] = "\n\n".join(system_parts)
        return contents, types.GenerateContentConfig(**config_params)

    def chat(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
    ) -> Message:
        contents, config = self._build_request(
            message=message,
            system=system,
            history=history,
            attachments=attachments,
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return Message(
            role=Message.Role.ASSISTANT,
            content=response.text or "",
        )

    def stream(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
    ) -> typing.Generator[str, None, None]:
        contents, config = self._build_request(
            message=message,
            system=system,
            history=history,
            attachments=attachments,
        )
        try:
            for chunk in self.client.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=config,
            ):
                text = chunk.text or ""
                if text:
                    yield text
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
            base_url=base_url if base_url else OPENAI_DEFAULT_BASE_URL,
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

    def _message_content(
        self,
        text: str,
        attachments: typing.Iterable[Attachment] = None,
    ) -> str | list[dict[str, typing.Any]]:
        image_attachments = [
            attachment for attachment in attachments or [] if attachment.is_image
        ]
        if not image_attachments:
            return text

        content: list[dict[str, typing.Any]] = []
        if text:
            content.append({"type": "text", "text": text})
        content.extend(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:"
                    + attachment.mime_type
                    + ";base64,"
                    + base64.b64encode(attachment.data).decode("ascii"),
                },
            }
            for attachment in image_attachments
        )
        return content

    def message_to_dict(self, message: Message) -> typing.Dict:
        return {
            "role": message.role.value,
            "content": self._message_content(message.content, message.attachments),
        }

    def chat(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
    ) -> Message:
        if history is None:
            history = []
        messages = [
            self.message_to_dict(m)
            for m in ([Message(Message.Role.SYSTEM, system)] if system != "" else [])
            + history
            + [Message(Message.Role.USER, message, attachments)]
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
        attachments: typing.Iterable[Attachment] = None,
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
                + [Message(Message.Role.USER, message, attachments)]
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


def create_bot(
    channel: str,
    api_key: str,
    model: str,
    base_url: str = "",
    thinking_enabled: bool = False,
) -> Bot:
    normalized_channel = (channel or "openai").lower()
    if normalized_channel == "gemini":
        return Gemini(api_key=api_key, model=model, base_url=base_url)
    if normalized_channel == "openai":
        return OpenAI(
            api_key=api_key,
            model=model,
            base_url=base_url,
            thinking_enabled=thinking_enabled,
        )
    raise ValueError(f"Unsupported channel: {channel}")
