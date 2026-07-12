import base64
import json
import typing

from google import genai
from google.genai import types
import openai
from .api import Attachment, Bot, Message, Tool
from .google_genai_compat import install_sse_comment_filter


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


def _execute_tools(
    tool_calls: list[dict], tools: list[Tool]
) -> list[dict]:
    tool_map = {t.name: t for t in tools}
    results = []
    for tc in tool_calls:
        name = tc["name"]
        args = tc["args"]
        tool = tool_map.get(name)
        result = tool.executor(args) if tool else f"Unknown tool: {name}"
        results.append({"name": name, "result": result})
    return results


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
        install_sse_comment_filter()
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

    def _build_tools_config(
        self, tools: list[Tool] | None
    ) -> list[types.Tool] | None:
        if not tools:
            return None
        declarations = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters=t.parameters,
            )
            for t in tools
        ]
        return [types.Tool(function_declarations=declarations)]

    def _build_request(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
        tools: list[Tool] | None = None,
    ) -> tuple[list[types.Content], types.GenerateContentConfig]:
        history_list = list(history or [])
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
        gemini_tools = self._build_tools_config(tools)
        if gemini_tools:
            config_params["tools"] = gemini_tools
        return contents, types.GenerateContentConfig(**config_params)

    def _handle_tool_calls_gemini(
        self,
        response: typing.Any,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        tools: list[Tool],
    ) -> typing.Any:
        function_calls = [
            part.function_call
            for candidate in (response.candidates or [])
            for part in (getattr(candidate.content, "parts", None) or [])
            if getattr(part, "function_call", None)
        ]
        if not function_calls:
            return response
        tool_map = {t.name: t for t in tools}
        model_parts = [types.Part(function_call=fc) for fc in function_calls]
        response_parts = [
            types.Part(
                function_response=types.FunctionResponse(
                    name=fc.name,
                    response={"result": (
                        tool_map[fc.name].executor(dict(fc.args))
                        if fc.name in tool_map
                        else f"Unknown tool: {fc.name}"
                    )},
                )
            )
            for fc in function_calls
        ]
        new_contents = list(contents) + [
            types.Content(role="model", parts=model_parts),
            types.Content(role="user", parts=response_parts),
        ]
        next_response = self.client.models.generate_content(
            model=self.model,
            contents=new_contents,
            config=config,
        )
        return self._handle_tool_calls_gemini(next_response, new_contents, config, tools)

    def chat(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
        tools: typing.Iterable[Tool] = None,
    ) -> Message:
        tools_list = list(tools or [])
        contents, config = self._build_request(
            message=message,
            system=system,
            history=history,
            attachments=attachments,
            tools=tools_list or None,
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        if tools_list:
            response = self._handle_tool_calls_gemini(response, contents, config, tools_list)
        text = "".join(
            part.text
            for candidate in (response.candidates or [])
            for part in (getattr(candidate.content, "parts", None) or [])
            if getattr(part, "text", None)
        )
        return Message(
            role=Message.Role.ASSISTANT,
            content=text,
        )

    def _stream_with_tools_gemini(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        tools: list[Tool],
    ) -> typing.Generator[str, None, None]:
        function_calls: list = []

        for chunk in self.client.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=config,
        ):
            for candidate in getattr(chunk, "candidates", None) or []:
                for part in getattr(getattr(candidate, "content", None), "parts", None) or []:
                    if getattr(part, "function_call", None):
                        function_calls.append(part.function_call)
            text = chunk.text or ""
            if text:
                yield text

        if function_calls and tools:
            tool_map = {t.name: t for t in tools}
            model_parts = [types.Part(function_call=fc) for fc in function_calls]
            response_parts = [
                types.Part(
                    function_response=types.FunctionResponse(
                        name=fc.name,
                        response={"result": (
                            tool_map[fc.name].executor(dict(fc.args))
                            if fc.name in tool_map
                            else f"Unknown tool: {fc.name}"
                        )},
                    )
                )
                for fc in function_calls
            ]
            new_contents = list(contents) + [
                types.Content(role="model", parts=model_parts),
                types.Content(role="user", parts=response_parts),
            ]
            yield from self._stream_with_tools_gemini(new_contents, config, tools)

    def stream(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
        tools: typing.Iterable[Tool] = None,
    ) -> typing.Generator[str, None, None]:
        tools_list = list(tools or [])
        contents, config = self._build_request(
            message=message,
            system=system,
            history=history,
            attachments=attachments,
            tools=tools_list or None,
        )
        try:
            yield from self._stream_with_tools_gemini(contents, config, tools_list)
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

    def _build_params(
        self,
        messages: list,
        tools: list[Tool] | None = None,
        stream: bool = False,
    ) -> dict:
        params: dict[str, typing.Any] = {
            "messages": messages,
            "model": self.model,
            "max_tokens": self.max_tokens,
        }
        if self.thinking_enabled:
            params["extra_body"] = {"thinking": {"type": "enabled"}}
        if stream:
            params["stream"] = True
        if tools:
            params["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
            params["tool_choice"] = "auto"
        return params

    def _message_content(
        self,
        text: str,
        attachments: typing.Iterable[Attachment] = None,
    ) -> str | list[dict[str, typing.Any]]:
        image_attachments = [a for a in (attachments or []) if a.is_image]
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
                    + a.mime_type
                    + ";base64,"
                    + base64.b64encode(a.data).decode("ascii"),
                },
            }
            for a in image_attachments
        )
        return content

    def message_to_dict(self, message: Message) -> typing.Dict:
        return {
            "role": message.role.value,
            "content": self._message_content(message.content, message.attachments),
        }

    def _build_messages(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
    ) -> list[dict]:
        prefix = [Message(Message.Role.SYSTEM, system)] if system else []
        msgs = list(history or [])
        suffix = [Message(Message.Role.USER, message, attachments)]
        return [self.message_to_dict(m) for m in prefix + msgs + suffix]

    def _run_tool_calls(
        self,
        tool_calls: list,
        tools: list[Tool],
        messages: list[dict],
    ) -> list[dict]:
        tool_map = {t.name: t for t in tools}
        assistant_msg: dict[str, typing.Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        }
        tool_results = []
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}
            tool = tool_map.get(tc.function.name)
            result = tool.executor(args) if tool else f"Unknown tool: {tc.function.name}"
            tool_results.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })
        return messages + [assistant_msg] + tool_results

    def chat(
        self,
        message: str,
        system: str = "",
        history: typing.Iterable[Message] = None,
        attachments: typing.Iterable[Attachment] = None,
        tools: typing.Iterable[Tool] = None,
    ) -> Message:
        MAX_TOOL_ROUNDS = 8
        tools_list = list(tools or [])
        messages = self._build_messages(message, system, history, attachments)
        try:
            for _ in range(MAX_TOOL_ROUNDS + 1):
                completion = self.client.chat.completions.create(
                    **self._build_params(messages, tools=tools_list or None)
                )
                choice = completion.choices[0] if completion.choices else None
                if choice and choice.message.tool_calls and tools_list:
                    messages = self._run_tool_calls(choice.message.tool_calls, tools_list, messages)
                    continue
                break

            content = choice.message.content or "" if choice else ""
            reasoning = getattr(choice.message, "reasoning_content", None) if choice else None
            if reasoning:
                content = f"<thinking>{reasoning}</thinking>{content}"
            if self.thinking_enabled and reasoning and not (choice.message.content if choice else None):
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
        tools: typing.Iterable[Tool] = None,
    ) -> typing.Generator[str, None, None]:
        tools_list = list(tools or [])
        messages = self._build_messages(message, system, history, attachments)
        try:
            yield from self._stream_with_tools(messages, tools_list)
        except GeneratorExit:
            pass

    def _stream_with_tools(
        self,
        messages: list[dict],
        tools: list[Tool],
    ) -> typing.Generator[str, None, None]:
        response = self.client.chat.completions.create(
            **self._build_params(messages, tools=tools or None, stream=True)
        )
        in_thinking = False
        has_content = False
        accumulated_tool_calls: dict[int, dict] = {}

        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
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
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in accumulated_tool_calls:
                        accumulated_tool_calls[idx] = {"id": "", "name": "", "arguments": ""}
                    if tc.id:
                        accumulated_tool_calls[idx]["id"] = tc.id
                    if tc.function and tc.function.name:
                        accumulated_tool_calls[idx]["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        accumulated_tool_calls[idx]["arguments"] += tc.function.arguments

        if in_thinking:
            yield "</thinking>"
        if self.thinking_enabled and not has_content and not accumulated_tool_calls:
            yield "\n\n⚠️ 模型只返回了思考内容，未返回最终回答。可以尝试提高 max_tokens 或重试。"

        if accumulated_tool_calls and tools:
            import openai as _openai
            tool_calls_objs = []
            for idx in sorted(accumulated_tool_calls.keys()):
                tc_data = accumulated_tool_calls[idx]
                mock_tc = type("TC", (), {
                    "id": tc_data["id"],
                    "function": type("F", (), {
                        "name": tc_data["name"],
                        "arguments": tc_data["arguments"],
                    })(),
                })()
                tool_calls_objs.append(mock_tc)

            messages2 = self._run_tool_calls(tool_calls_objs, tools, messages)
            yield from self._stream_with_tools(messages2, tools)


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
