from __future__ import annotations

import base64
from collections.abc import AsyncIterator

import anthropic
import anyio
import httpx

from src.core.chat import (
    ChatRequest,
    MAX_TOOL_ROUNDS,
    ProviderError,
    Role,
    StreamEvent,
    Tool,
    ToolResult,
    error_message,
)


DEFAULT_BASE_URL = "https://api.anthropic.com"


class ClaudeProvider:
    def __init__(self, api_key: str, model: str, base_url: str, thinking: bool) -> None:
        self.model = model
        self.thinking = thinking
        self._api_key = api_key
        self._base_url = base_url or DEFAULT_BASE_URL
        self.client: anthropic.AsyncAnthropic | None = None
        self._lock = anyio.Lock()

    def _make_client(self) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=1200,
        )

    async def aclose(self) -> None:
        async with self._lock:
            client = self.client
            self.client = None
            if client is not None:
                await client.close()

    async def events(
        self, request: ChatRequest, streaming: bool
    ) -> AsyncIterator[StreamEvent]:
        async with self._lock:
            try:
                client = self.client or self._make_client()
                self.client = client
                messages = self._messages(request)
                if streaming:
                    async for event in self._stream(client, messages, request):
                        yield event
                else:
                    async for event in self._complete(client, messages, request):
                        yield event
            except anthropic.AnthropicError as error:
                raise ProviderError(error_message(error)) from error
            except httpx.HTTPError as error:
                raise ProviderError(error_message(error)) from error
            except RuntimeError as error:
                raise ProviderError(error_message(error)) from error

    def _messages(self, request: ChatRequest) -> list[dict[str, object]]:
        messages = [
            self._message(message.role, message.content, message.attachments)
            for message in request.history
            if message.role is not Role.SYSTEM
        ]
        messages.append(self._message(Role.USER, request.message, request.attachments))
        return messages

    def _message(self, role: Role, text: str, attachments: list) -> dict[str, object]:
        images = [attachment for attachment in attachments if attachment.is_image]
        content: str | list[dict[str, object]] = text
        if images:
            content = ([{"type": "text", "text": text}] if text else []) + [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": image.mime_type,
                        "data": base64.b64encode(image.data).decode("ascii"),
                    },
                }
                for image in images
            ]
        return {"role": "assistant" if role is Role.ASSISTANT else "user", "content": content}

    def _params(self, request: ChatRequest, messages: list[dict[str, object]]) -> dict[str, object]:
        params: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 64000,
        }
        if request.system:
            params["system"] = request.system
        if request.tools:
            params["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                }
                for tool in request.tools
            ]
        if self.thinking:
            params["thinking"] = {"type": "enabled", "budget_tokens": 16000}
        return params

    async def _complete(
        self,
        client: anthropic.AsyncAnthropic,
        messages: list[dict[str, object]],
        request: ChatRequest,
    ) -> AsyncIterator[StreamEvent]:
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            response = await client.messages.create(**self._params(request, messages))
            calls: list[tuple[str, str, dict[str, object]]] = []
            has_output = False
            assistant_content = [block.model_dump(mode="json") for block in response.content]
            for block in response.content:
                match block.type:
                    case "thinking":
                        has_output = True
                        yield StreamEvent.thinking(block.thinking)
                    case "text":
                        if block.text:
                            has_output = True
                            yield StreamEvent.text(block.text)
                    case "tool_use":
                        calls.append((block.id, block.name, block.input))
            if calls:
                if round_number == MAX_TOOL_ROUNDS:
                    raise ProviderError("Tool call limit reached")
                messages, notices = self._tool_messages(messages, assistant_content, calls, request.tools)
                for notice in notices:
                    yield StreamEvent.notice(notice)
                continue
            if has_output:
                return
            raise ProviderError("Empty response from chat")

    async def _stream(
        self,
        client: anthropic.AsyncAnthropic,
        messages: list[dict[str, object]],
        request: ChatRequest,
    ) -> AsyncIterator[StreamEvent]:
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            async with client.messages.stream(**self._params(request, messages)) as stream:
                async for event in stream:
                    if event.type != "content_block_delta":
                        continue
                    match event.delta.type:
                        case "thinking_delta":
                            yield StreamEvent.thinking(event.delta.thinking)
                        case "text_delta":
                            yield StreamEvent.text(event.delta.text)
                response = await stream.get_final_message()
            calls = [
                (block.id, block.name, block.input)
                for block in response.content
                if block.type == "tool_use"
            ]
            if calls:
                if round_number == MAX_TOOL_ROUNDS:
                    raise ProviderError("Tool call limit reached")
                messages, notices = self._tool_messages(
                    messages,
                    [block.model_dump(mode="json") for block in response.content],
                    calls,
                    request.tools,
                )
                for notice in notices:
                    yield StreamEvent.notice(notice)
                continue
            thinking = [block.thinking for block in response.content if block.type == "thinking"]
            if any(block.type == "text" and block.text for block in response.content):
                return
            if thinking and self.thinking:
                yield StreamEvent.text("\n\n⚠️ 模型只返回了思考内容，未返回最终回答。可以尝试提高 max_tokens 或重试。")
                return
            raise ProviderError("Empty response from stream")

    def _tool_messages(
        self,
        messages: list[dict[str, object]],
        assistant_content: list[object],
        calls: list[tuple[str, str, dict[str, object]]],
        tools: list[Tool],
    ) -> tuple[list[dict[str, object]], list[str]]:
        by_name = {tool.name: tool for tool in tools}
        notices: list[str] = []
        results: list[dict[str, object]] = []
        for identifier, name, arguments in calls:
            tool = by_name.get(name)
            result = tool.execute(arguments) if tool else ToolResult(f"Unknown tool: {name}")
            notices.extend(result.notices)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": identifier,
                    "content": result.content,
                }
            )
        return [
            *messages,
            {"role": "assistant", "content": assistant_content},
            {"role": "user", "content": results},
        ], notices
