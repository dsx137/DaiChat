from __future__ import annotations

# noqa: SIZE_OK - concrete model, agent, resource, and cleanup ownership is one boundary

from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Thread
from typing import Annotated, TypeVar

import anyio
import httpx
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models import DEFAULT_HTTP_TIMEOUT, Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.profiles.openai import OPENAI_REASONING_EFFORT_MAP
from pydantic_ai.usage import UsageLimits

from src.core.turns import PatchOperation
from src.infrastructure.config import (
    BACKEND_MODS_PATH,
    FRONTEND_MODS_PATH,
    AppConfig,
    PlatformConfig,
    SessionSettings,
)
from src.infrastructure.mods import (
    ModAccessError,
    ModCatalog,
    build_backend_catalog,
    discover_frontend_mods,
    expand_frontend_mods,
)

CleanupArgument = TypeVar("CleanupArgument")
_ASSEMBLER_INSTRUCTIONS = (
    "Act as the information loader for the current turn. "
    "The mods field is the current backend Mod tree, where every node has name, status, desc, info, and details. "
    "Loaded nodes have status loaded, real info or NONE, and only direct children in details; loaded leaves have empty details. "
    "Unloaded nodes have status unloaded, UNLOADED info and details, and disclose no descendants. "
    "Discover relevant paths parent first: load a visible child, inspect the refreshed tree, then load its visible child; never request a hidden descendant. "
    "Pass tool paths as JSON arrays of literal node names: [] selects a root; names are case-insensitive, including names containing / or looking numeric. Never use slash-delimited strings or numeric indexes. "
    "Use load_backend_mod to load paths containing concrete, context-relevant settings for people, "
    "locations, organizations, items, abilities, relationships, properties, constraints, conditions, "
    "changes, exact names, values, rules, and distinctions. "
    "Root Mods cannot be unloaded. Use drop_backend_mod conservatively for non-root parts only when their content is confirmed no longer needed; dropping a part also unloads its descendants. "
    "Do not invent information and do not load unrelated material. "
    "Set done=true only when the loaded tree has the information needed for the current turn; otherwise continue discovery."
)
_SCRIBER_INSTRUCTIONS = (
    "Record the plot state comprehensively with precise, granular JSON Patch operations. "
    "Capture supported details about characters and other entities, relationships, locations, "
    "inventory and resources, physical and emotional conditions, goals, knowledge, secrets, "
    "time, scenes, event progression, and numeric values. "
    "Preserve existing state unless the conversation changes it, delete only explicitly invalidated data, "
    "and never invent unsupported information."
)


class AssemblerContext(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    done: bool = False


class ScriberPatchList(BaseModel):
    model_config = ConfigDict(frozen=True)

    operations: tuple[Annotated[PatchOperation, Field(discriminator="op")], ...]


@dataclass(frozen=True, slots=True)
class StageAgents:
    assembler: Agent[ModCatalog, AssemblerContext] | None
    chatter: Agent[None, str]
    scriber: Agent[None, ScriberPatchList] | None
    compactor: Agent[None, str] | None
    assembler_limits: UsageLimits
    chatter_limits: UsageLimits
    scriber_limits: UsageLimits
    compactor_limits: UsageLimits


@dataclass(slots=True)
class TurnRuntime:
    stage_agents: StageAgents
    backend_agents_enabled: bool = True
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
        super().__init__(api_key=api_key, base_url=base_url, http_client=http_client)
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


def load_backend_mod(
    context: RunContext[ModCatalog], backend_id: str, path: tuple[str, ...] = ()
) -> str:
    """Load one backend Mod part so it is exposed to all agents."""
    try:
        return context.deps.load(backend_id, path=path)
    except ModAccessError as error:
        raise ModelRetry(str(error)) from None


def drop_backend_mod(
    context: RunContext[ModCatalog], backend_id: str, path: tuple[str, ...] = ()
) -> str:
    """Drop one loaded backend Mod part so it is no longer exposed to agents."""
    try:
        return context.deps.drop(backend_id, path=path)
    except ModAccessError as error:
        raise ModelRetry(str(error)) from None


def _thinking_settings(platform: PlatformConfig, thinking: str | bool) -> dict[str, str | bool]:
    if platform.channel.casefold() == "openai":
        efforts: dict[str | bool, str] = dict(OPENAI_REASONING_EFFORT_MAP)
        return {"openai_reasoning_effort": efforts.get(thinking, str(thinking))}
    return {"thinking": thinking}


def build_stage_agents(
    frontend_platform: PlatformConfig,
    frontend_model_name: str,
    frontend_thinking: str | bool = False,
    backend_platform: PlatformConfig | None = None,
    backend_model_name: str | None = None,
    backend_thinking: str | bool = False,
    backend_preset: str = "",
    *,
    backend_agents_enabled: bool = True,
) -> StageAgents:
    frontend_model = model_for(frontend_platform, frontend_model_name)
    allocated_models = [frontend_model]
    try:
        if backend_agents_enabled:
            compactor_settings = _thinking_settings(backend_platform or frontend_platform, backend_thinking)
            backend_model = (
                frontend_model
                if backend_platform is None and backend_model_name is None
                else model_for(
                    backend_platform or frontend_platform,
                    backend_model_name or frontend_model_name,
                )
            )
            allocated_models.append(backend_model)
        else:
            backend_model = frontend_model
            compactor_settings = _thinking_settings(frontend_platform, frontend_thinking)
        chatter_settings = {**_thinking_settings(frontend_platform, frontend_thinking), "tool_choice": "none"}
        return StageAgents(
            assembler=(
                Agent(
                    backend_model,
                    deps_type=ModCatalog,
                    output_type=AssemblerContext,
                    instructions=(backend_preset, _ASSEMBLER_INSTRUCTIONS),
                    model_settings=compactor_settings,
                    tools=(load_backend_mod, drop_backend_mod),
                    toolsets=(),
                )
                if backend_agents_enabled
                else None
            ),
            chatter=Agent(
                frontend_model,
                deps_type=type(None),
                output_type=str,
                model_settings=chatter_settings,
                retries=0,
                tools=(),
                toolsets=(),
            ),
            scriber=(
                Agent(
                    backend_model,
                    deps_type=type(None),
                    output_type=ScriberPatchList,
                    instructions=(backend_preset, _SCRIBER_INSTRUCTIONS),
                    model_settings=compactor_settings,
                    tools=(),
                    toolsets=(),
                )
                if backend_agents_enabled
                else None
            ),
            compactor=(
                Agent(
                    backend_model,
                    deps_type=type(None),
                    output_type=str,
                    instructions=backend_preset,
                    model_settings=compactor_settings,
                    tools=(),
                    toolsets=(),
                )
                if backend_agents_enabled
                else None
            ),
            assembler_limits=UsageLimits(request_limit=64),
            chatter_limits=UsageLimits(request_limit=1, tool_calls_limit=0),
            scriber_limits=UsageLimits(request_limit=64),
            compactor_limits=UsageLimits(request_limit=1, tool_calls_limit=0),
        )
    except Exception:
        _close_models_sync(allocated_models)
        raise


def build_runtime(
    config: AppConfig, settings: SessionSettings
) -> tuple[TurnRuntime | None, ModCatalog]:
    empty_catalog = ModCatalog((), {})
    frontend_platform = config.platforms.get(settings.frontend.platform)
    if frontend_platform is None or not frontend_platform.api_key.strip():
        return None, empty_catalog
    if settings.backend_agents_enabled:
        backend_platform = config.platforms.get(settings.backend.platform)
        if backend_platform is None or not backend_platform.api_key.strip():
            return None, empty_catalog
    else:
        backend_platform = None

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
            backend_platform=backend_platform,
            backend_model_name=(
                settings.backend.model if backend_platform is not None else None
            ),
            backend_thinking=settings.backend.thinking,
            backend_preset=settings.backend.preset,
            backend_agents_enabled=settings.backend_agents_enabled,
        )
        catalog = (
            build_backend_catalog(
                BACKEND_MODS_PATH, settings.backend.mods, placeholder_values
            )
            if settings.backend_agents_enabled
            else empty_catalog
        )
        frontend_mods = discover_frontend_mods(
            FRONTEND_MODS_PATH, placeholder_values
        )
        return (
            TurnRuntime(
                stage_agents=stages,
                backend_agents_enabled=settings.backend_agents_enabled,
                frontend_mod_expansion=expand_frontend_mods(
                    frontend_mods, settings.frontend.mods
                ),
            ),
            catalog,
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
            agent.model
            for agent in (stages.assembler, stages.chatter, stages.scriber, stages.compactor)
            if agent is not None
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
