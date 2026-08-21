from __future__ import annotations

from collections.abc import AsyncIterator

import anyio
import aiohttp
import httpx
from google import genai
from google.genai import errors, types

from src.core.chat import Attachment, ChatRequest, MAX_TOOL_ROUNDS, Message, ProviderError, Role, StreamEvent, Tool, ToolResult, error_message


class GeminiProvider:
    def __init__(self, api_key: str, model: str, base_url: str, thinking: bool) -> None:
        options = types.HttpOptions(timeout=120_000)
        if base_url:
            endpoint, version = _endpoint(base_url)
            options = types.HttpOptions(base_url=endpoint, api_version=version, headers={"x-goog-api-key": api_key}, timeout=120_000)
        self._api_key = api_key
        self._options = options
        self.model = model
        self.thinking = thinking
        self.client: genai.Client | None = None
        self._lock = anyio.Lock()

    def _make_client(self) -> genai.Client:
        return genai.Client(api_key=self._api_key, http_options=self._options)

    async def aclose(self) -> None:
        async with self._lock:
            client = self.client
            self.client = None
            if client is None:
                return
            error: ProviderError | None = None
            try:
                await client.aio.aclose()
            except (errors.APIError, httpx.HTTPError, aiohttp.ClientError, RuntimeError) as close_error:
                error = ProviderError(error_message(close_error))
            try:
                client.close()
            except (errors.APIError, httpx.HTTPError, aiohttp.ClientError, RuntimeError) as close_error:
                if error is None:
                    error = ProviderError(error_message(close_error))
            if error is not None:
                raise error

    async def events(self, request: ChatRequest, streaming: bool) -> AsyncIterator[StreamEvent]:
        async with self._lock:
            try:
                client = self.client or self._make_client()
                self.client = client
                contents, config = self._request(request)
            except (errors.APIError, httpx.HTTPError, aiohttp.ClientError, RuntimeError, ValueError) as error:
                raise ProviderError(error_message(error)) from error
            try:
                if streaming:
                    async for event in self._stream(client, contents, config, request.tools):
                        yield event
                else:
                    async for event in self._complete(client, contents, config, request.tools):
                        yield event
            except errors.APIError as error:
                raise ProviderError(error_message(error)) from error
            except (httpx.HTTPError, aiohttp.ClientError) as error:
                raise ProviderError(error_message(error)) from error
            except RuntimeError as error:
                raise ProviderError(error_message(error)) from error

    def _request(self, request: ChatRequest) -> tuple[list[types.Content], types.GenerateContentConfig]:
        system = [request.system] if request.system else []
        system.extend(message.content for message in request.history if message.role is Role.SYSTEM and message.content)
        contents = [self._content(message) for message in request.history if message.role is not Role.SYSTEM and (message.content or message.attachments)]
        contents.append(types.Content(role="user", parts=self._parts(request.message, request.attachments)))
        thinking_config = None
        if self.thinking:
            thinking_config = (
                types.ThinkingConfig(thinking_budget=-1, include_thoughts=True)
                if "gemini-2.5" in self.model.casefold()
                else types.ThinkingConfig(thinking_level="HIGH", include_thoughts=True)
            )
        declarations = [
            types.FunctionDeclaration(name=tool.name, description=tool.description, parameters_json_schema=tool.parameters)
            for tool in request.tools
        ]
        return contents, types.GenerateContentConfig(
            max_output_tokens=65536,
            system_instruction="\n\n".join(system) or None,
            thinking_config=thinking_config,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
        )

    def _content(self, message: Message) -> types.Content:
        role = "user" if message.role is Role.USER else "model"
        return types.Content(role=role, parts=self._parts(message.content, message.attachments))

    def _parts(self, text: str, attachments: list[Attachment]) -> list[types.Part]:
        parts = [types.Part.from_text(text=text)] if text else []
        parts.extend(types.Part.from_bytes(data=item.data, mime_type=item.mime_type) for item in attachments if item.is_image)
        return parts or [types.Part.from_text(text="")]

    async def _complete(
        self,
        client: genai.Client,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        tools: list[Tool],
    ) -> AsyncIterator[StreamEvent]:
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            response = await client.aio.models.generate_content(model=self.model, contents=contents, config=config)
            calls = list(response.function_calls or [])
            if calls:
                if round_number == MAX_TOOL_ROUNDS:
                    raise ProviderError("Tool call limit reached")
                contents, notices = self._tool_contents(contents, calls, tools)
                for notice in notices:
                    yield StreamEvent.notice(notice)
                continue
            emitted = False
            for event in _parts_events(response):
                emitted = True
                yield event
            if emitted:
                return
            raise ProviderError("Empty response from chat")

    async def _stream(
        self,
        client: genai.Client,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        tools: list[Tool],
    ) -> AsyncIterator[StreamEvent]:
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            calls = []
            emitted = False
            async for chunk in await client.aio.models.generate_content_stream(model=self.model, contents=contents, config=config):
                calls.extend(chunk.function_calls or [])
                for event in _parts_events(chunk):
                    emitted = True
                    yield event
            if calls:
                if round_number == MAX_TOOL_ROUNDS:
                    raise ProviderError("Tool call limit reached")
                contents, notices = self._tool_contents(contents, calls, tools)
                for notice in notices:
                    yield StreamEvent.notice(notice)
                continue
            if emitted:
                return
            raise ProviderError("Empty response from stream")

    def _tool_contents(
        self,
        contents: list[types.Content],
        calls: list[types.FunctionCall],
        tools: list[Tool],
    ) -> tuple[list[types.Content], list[str]]:
        by_name = {tool.name: tool for tool in tools}
        responses: list[types.Part] = []
        notices: list[str] = []
        for call in calls:
            result = by_name.get(call.name).execute(dict(call.args or {})) if call.name in by_name else ToolResult(f"Unknown tool: {call.name}")
            notices.extend(result.notices)
            responses.append(types.Part.from_function_response(name=call.name, response={"result": result.content}))
        model_parts = [types.Part(function_call=call) for call in calls]
        return [*contents, types.Content(role="model", parts=model_parts), types.Content(role="tool", parts=responses)], notices


def _endpoint(base_url: str) -> tuple[str, str | None]:
    normalized = base_url.rstrip("/")
    for suffix in ("/v1beta", "/v1alpha", "/v1"):
        if normalized.lower().endswith(suffix):
            return normalized[: -len(suffix)], suffix.removeprefix("/")
    return normalized, None


def _parts_events(response: types.GenerateContentResponse) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    for candidate in response.candidates or []:
        content = candidate.content
        if content is None:
            continue
        for part in content.parts or []:
            if part.text:
                events.append(StreamEvent.thinking(part.text) if part.thought else StreamEvent.text(part.text))
    return events
