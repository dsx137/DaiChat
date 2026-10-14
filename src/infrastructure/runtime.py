from __future__ import annotations

# noqa: SIZE_OK - concrete model, agent, resource, and cleanup ownership is one boundary

from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from threading import Thread
from typing import TypeVar
from urllib.parse import urlsplit, urlunsplit

import anyio
import httpx
from google.genai import Client
from pydantic_ai import Agent
from pydantic_ai.models import DEFAULT_HTTP_TIMEOUT, Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.profiles.openai import OPENAI_REASONING_EFFORT_MAP
from pydantic_ai.usage import UsageLimits

from src.infrastructure.config import (
    FRONTEND_MODS_PATH,
    AppConfig,
    PlatformConfig,
    SessionSettings,
)
from src.infrastructure.mods import discover_frontend_mods, expand_frontend_mods

CleanupArgument = TypeVar("CleanupArgument")
@dataclass(frozen=True, slots=True)
class StageAgents:
    chatter: Agent[None, str]
    chatter_limits: UsageLimits


@dataclass(slots=True)
class TurnRuntime:
    stage_agents: StageAgents
    frontend_mod_expansion: str = ""
    _close_lock: anyio.Lock = field(default_factory=anyio.Lock, init=False, repr=False)
    _closed_operations: set[tuple[int, str]] = field(
        default_factory=set, init=False, repr=False
    )
    _closed: bool = field(default=False, init=False, repr=False)

    async def aclose(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            await _close_stage_agents(self.stage_agents, self._closed_operations)
            self._closed = True


@dataclass(frozen=True, slots=True)
class ModelConfigurationError(Exception):
    channel: str

    def __str__(self) -> str:
        return f"Unsupported model channel: {self.channel}"


class _SseCommentStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream) -> None:
        self._stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        buffer = b""
        async for chunk in self._stream:
            buffer += chunk
            while (newline := buffer.find(b"\n")) >= 0:
                line, buffer = buffer[: newline + 1], buffer[newline + 1 :]
                if not line.startswith(b":"):
                    yield line
        if buffer and not buffer.startswith(b":"):
            yield buffer

    async def aclose(self) -> None:
        await self._stream.aclose()


class _SseCommentTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self._transport = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._transport.handle_async_request(request)
        content_type = response.headers.get("content-type", "")
        if content_type.split(";", maxsplit=1)[0].casefold() != "text/event-stream":
            return response
        return httpx.Response(
            response.status_code,
            headers=response.headers,
            stream=_SseCommentStream(response.stream),
            request=request,
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self._transport.aclose()


def _google_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(DEFAULT_HTTP_TIMEOUT, connect=5),
        transport=_SseCommentTransport(),
    )


class _KeepaliveGoogleProvider(GoogleProvider):
    def __init__(self, *, api_key: str, base_url: str | None) -> None:
        http_client = _google_http_client()
        if base_url is not None:
            url = urlsplit(base_url)
            path = url.path.rstrip("/")
            if path == "/v1" or path.endswith("/v1"):
                http_options = self._build_http_options(
                    http_client=http_client,
                    base_url=urlunsplit(
                        (url.scheme, url.netloc, path[:-3], url.query, url.fragment)
                    ),
                )
                http_options.api_version = "v1"
                super().__init__(
                    client=Client(api_key=api_key, http_options=http_options)
                )
            else:
                super().__init__(
                    api_key=api_key, base_url=base_url, http_client=http_client
                )
        else:
            super().__init__(api_key=api_key, base_url=None, http_client=http_client)
        self._own_http_client = http_client
        self._http_client_factory = _google_http_client


def model_for(platform: PlatformConfig, model_name: str) -> Model:
    match platform.channel.casefold():
        case "openai":
            return OpenAIChatModel(
                model_name,
                provider=OpenAIProvider(
                    api_key=platform.api_key, base_url=platform.base_url or None
                ),
            )
        case "gemini":
            return GoogleModel(
                model_name,
                provider=_KeepaliveGoogleProvider(
                    api_key=platform.api_key,
                    base_url=platform.base_url or None,
                ),
            )
        case "claude":
            return AnthropicModel(
                model_name,
                provider=AnthropicProvider(
                    api_key=platform.api_key, base_url=platform.base_url or None
                ),
            )
        case channel:
            raise ModelConfigurationError(channel)


def _thinking_settings(platform: PlatformConfig, thinking: str | bool) -> dict[str, str | bool]:
    if platform.channel.casefold() == "openai":
        efforts: dict[str | bool, str] = dict(OPENAI_REASONING_EFFORT_MAP)
        return {"openai_reasoning_effort": efforts.get(thinking, str(thinking))}
    return {"thinking": thinking}


def build_stage_agents(
    frontend_platform: PlatformConfig,
    frontend_model_name: str,
    frontend_thinking: str | bool = False,
) -> StageAgents:
    frontend_model = model_for(frontend_platform, frontend_model_name)
    allocated_models = [frontend_model]
    try:
        chatter_settings = _thinking_settings(frontend_platform, frontend_thinking)
        return StageAgents(
            chatter=Agent(
                frontend_model,
                deps_type=type(None),
                output_type=str,
                model_settings=chatter_settings,
                retries=0,
            ),
            chatter_limits=UsageLimits(request_limit=1),
        )
    except Exception:
        _close_models_sync(allocated_models)
        raise


def build_runtime(
    config: AppConfig, settings: SessionSettings
) -> TurnRuntime | None:
    frontend_platform = config.platforms.get(settings.frontend.platform)
    if frontend_platform is None or not frontend_platform.api_key.strip():
        return None

    stages: StageAgents | None = None
    try:
        placeholder_values = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "nickname": settings.nickname,
        }
        stages = build_stage_agents(
            frontend_platform=frontend_platform,
            frontend_model_name=settings.frontend.model or "",
            frontend_thinking=settings.frontend.thinking,
        )
        frontend_mods = discover_frontend_mods(FRONTEND_MODS_PATH, placeholder_values)
        return TurnRuntime(
            stage_agents=stages,
            frontend_mod_expansion=expand_frontend_mods(
                frontend_mods, settings.frontend.mods
            ),
        )
    except Exception:  # noqa: BLE001 - construction rollback must close any allocated provider
        if stages is not None:
            _close_stage_agents_sync(stages)
        raise


async def _close_stage_agents(
    stages: StageAgents | None,
    closed_operations: set[tuple[int, str]] | None = None,
) -> None:
    if stages is None:
        return
    await _close_models(
        (
            stages.chatter.model,
        ),
        closed_operations,
    )


def _close_stage_agents_sync(stages: StageAgents) -> None:
    _run_cleanup(_close_stage_agents, stages)


def _close_models_sync(models: Iterable[Model]) -> None:
    _run_cleanup(_close_models, tuple(models))


def _run_cleanup(
    cleanup: Callable[[CleanupArgument], Awaitable[None]],
    argument: CleanupArgument,
) -> None:
    if _async_loop_running():
        errors: list[BaseException] = []

        def run() -> None:
            try:
                anyio.run(cleanup, argument)
            except BaseException as error:
                errors.append(error)

        thread = Thread(target=run)
        thread.start()
        thread.join()
        if errors:
            raise errors[0]
        return
    anyio.run(cleanup, argument)


def _async_loop_running() -> bool:
    try:
        import asyncio

        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


async def _close_models(
    models: Iterable[Model], closed_operations: set[tuple[int, str]] | None = None
) -> None:
    closed_models: set[int] = set()
    closed_operations = closed_operations if closed_operations is not None else set()
    close_error: BaseException | None = None
    for model in models:
        if id(model) in closed_models:
            continue
        closed_models.add(id(model))
        provider = model.provider
        match provider:
            case OpenAIProvider() | AnthropicProvider():
                operation = (id(model), "close")
                if operation in closed_operations:
                    continue
                try:
                    await provider.client.close()
                except BaseException as error:  # noqa: BLE001 - cleanup must retain cancellation for retry
                    if close_error is None:
                        close_error = error
                else:
                    closed_operations.add(operation)
            case GoogleProvider():
                async_operation = (id(model), "async_close")
                if async_operation not in closed_operations:
                    try:
                        await provider.client.aio.aclose()
                    except BaseException as error:  # noqa: BLE001 - cleanup must retain cancellation for retry
                        if close_error is None:
                            close_error = error
                    else:
                        closed_operations.add(async_operation)
                sync_operation = (id(model), "sync_close")
                if sync_operation not in closed_operations:
                    try:
                        provider.client.close()
                    except BaseException as error:  # noqa: BLE001 - cleanup must retain cancellation for retry
                        if close_error is None:
                            close_error = error
                    else:
                        closed_operations.add(sync_operation)
            case None:
                continue
    if close_error is not None:
        raise close_error
