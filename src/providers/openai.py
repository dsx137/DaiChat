from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import anyio
import httpx
import openai

from src.core.chat import ChatRequest, MAX_TOOL_ROUNDS, ProviderError, Role, StreamEvent, Tool, ToolResult, error_message


DEFAULT_BASE_URL = "https://api.openai.com/v1"


@dataclass(slots=True)
class ToolCall:
    identifier: str
    name: str
    arguments: str


# OpenAI streams tool calls as fragmented delta chunks (id, name, and arguments arrive separately
# across multiple chunks). ToolCallBuffer accumulates one tool call across its chunks by index.
@dataclass(slots=True)
class ToolCallBuffer:
    identifier: str = ""
    name: str = ""
    arguments: str = ""


class OpenAIProvider:
    def __init__(self, api_key: str, model: str, base_url: str, thinking: bool) -> None:
        self.model = model
        self.thinking = thinking
        self._api_key = api_key
        self._base_url = base_url or DEFAULT_BASE_URL
        self.client: openai.AsyncOpenAI | None = None
        self._lock = anyio.Lock()

    def _make_client(self) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(api_key=self._api_key, base_url=self._base_url)

    async def aclose(self) -> None:
        async with self._lock:
            client = self.client
            self.client = None
            if client is not None:
                await client.close()

    async def events(self, request: ChatRequest, streaming: bool) -> AsyncIterator[StreamEvent]:
        async with self._lock:
            try:
                client = self.client or self._make_client()
                self.client = client
                messages = self._messages(request)
                if streaming:
                    async for event in self._stream(client, messages, request.tools):
                        yield event
                else:
                    async for event in self._complete(client, messages, request.tools):
                        yield event
            except openai.OpenAIError as error:
                raise ProviderError(error_message(error)) from error
            except httpx.HTTPError as error:
                raise ProviderError(error_message(error)) from error
            except RuntimeError as error:
                raise ProviderError(error_message(error)) from error

    def _messages(self, request: ChatRequest) -> list[dict[str, object]]:
        messages = [self._message(message.role, message.content, message.attachments) for message in request.history]
        if request.system:
            messages.insert(0, self._message(Role.SYSTEM, request.system, []))
        messages.append(self._message(Role.USER, request.message, request.attachments))
        return messages

    def _message(self, role: Role, text: str, attachments: list) -> dict[str, object]:
        images = [attachment for attachment in attachments if attachment.is_image]
        content: str | list[dict[str, object]] = text
        if images:
            content = ([{"type": "text", "text": text}] if text else []) + [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image.mime_type};base64,{base64.b64encode(image.data).decode('ascii')}"
                    },
                }
                for image in images
            ]
        return {"role": role.value, "content": content}

    def _params(self, messages: list[dict[str, object]], tools: list[Tool]) -> dict[str, object]:
        params: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 65536,
            "reasoning_effort": "high" if self.thinking else "none",
        }
        if tools:
            params["tools"] = [
                {"type": "function", "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters}}
                for tool in tools
            ]
            params["tool_choice"] = "auto"
        return params

    async def _complete(
        self,
        client: openai.AsyncOpenAI,
        messages: list[dict[str, object]],
        tools: list[Tool],
    ) -> AsyncIterator[StreamEvent]:
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            completion = await client.chat.completions.create(**self._params(messages, tools))
            choice = completion.choices[0] if completion.choices else None
            if choice is None:
                raise ProviderError("Empty response from chat")
            tool_calls = [
                ToolCall(call.id, call.function.name, call.function.arguments)
                for call in choice.message.tool_calls or []
            ]
            if tool_calls:
                if round_number == MAX_TOOL_ROUNDS:
                    raise ProviderError("Tool call limit reached")
                messages, notices = self._tool_messages(messages, tool_calls, tools)
                for notice in notices:
                    yield StreamEvent.notice(notice)
                continue
            reasoning = getattr(choice.message, "reasoning_content", None)
            content = choice.message.content or ""
            if reasoning:
                yield StreamEvent.thinking(str(reasoning))
            if content:
                yield StreamEvent.text(content)
                return
            if reasoning and self.thinking:
                yield StreamEvent.text("\n\n⚠️ 模型只返回了思考内容，未返回最终回答。可以尝试提高 max_tokens 或重试。")
                return
            raise ProviderError("Empty response from chat")

    async def _stream(
        self,
        client: openai.AsyncOpenAI,
        messages: list[dict[str, object]],
        tools: list[Tool],
    ) -> AsyncIterator[StreamEvent]:
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            response = await client.chat.completions.create(**self._params(messages, tools), stream=True)
            buffers: dict[int, ToolCallBuffer] = {}
            has_text = False
            has_thinking = False
            async for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    has_thinking = True
                    yield StreamEvent.thinking(str(reasoning))
                if delta.content:
                    has_text = True
                    yield StreamEvent.text(delta.content)
                for call in delta.tool_calls or []:
                    buffer = buffers.setdefault(call.index, ToolCallBuffer())
                    if call.id:
                        buffer.identifier = call.id
                    if call.function and call.function.name:
                        buffer.name += call.function.name
                    if call.function and call.function.arguments:
                        buffer.arguments += call.function.arguments
            calls = [ToolCall(buffer.identifier, buffer.name, buffer.arguments) for _, buffer in sorted(buffers.items())]
            if calls:
                if round_number == MAX_TOOL_ROUNDS:
                    raise ProviderError("Tool call limit reached")
                messages, notices = self._tool_messages(messages, calls, tools)
                for notice in notices:
                    yield StreamEvent.notice(notice)
                continue
            if has_text:
                return
            if has_thinking and self.thinking:
                yield StreamEvent.text("\n\n⚠️ 模型只返回了思考内容，未返回最终回答。可以尝试提高 max_tokens 或重试。")
                return
            raise ProviderError("Empty response from stream")

    def _tool_messages(
        self,
        messages: list[dict[str, object]],
        calls: list[ToolCall],
        tools: list[Tool],
    ) -> tuple[list[dict[str, object]], list[str]]:
        by_name = {tool.name: tool for tool in tools}
        notices: list[str] = []
        results: list[dict[str, object]] = []
        for call in calls:
            result = self._run_tool(by_name.get(call.name), call.name, call.arguments)
            notices.extend(result.notices)
            results.append({"role": "tool", "tool_call_id": call.identifier, "content": result.content})
        assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": call.identifier, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
                for call in calls
            ],
        }
        return [*messages, assistant, *results], notices

    def _run_tool(self, tool: Tool | None, name: str, arguments: str) -> ToolResult:
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            parsed = {}
        values = parsed if isinstance(parsed, dict) else {}
        return tool.execute(values) if tool else ToolResult(f"Unknown tool: {name}")
