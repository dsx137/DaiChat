from __future__ import annotations

from collections.abc import Awaitable, Callable

import chainlit as cl
from chainlit.chat_context import chat_context
from chainlit.config import config as chainlit_config
from chainlit.context import context
from chainlit.logger import logger

from src.core.chat import ChatSession
from src.core.commands import CONTINUE_PROMPT, GenerationIntent, process_command
from src.core.turns import JsonObject
from src.infrastructure import http_debug
from src.infrastructure.config import (
    AppConfig,
    PlatformSettings,
    SessionSettings,
    apply_platform_settings,
    load_config,
    save_session_settings,
)
from src.infrastructure.runtime import build_runtime
from src.ui import chat as ui
from src.ui import generation
from src.ui.generation_jobs import generation_jobs
from src.ui.platforms import platform_settings
from src.ui.settings import session_settings, settings_tabs


DEFAULT_NICKNAME = "Assistant"
HTTP_VERBOSE_STATE_KEY = "http_verbose_enabled"


@cl.on_chat_start
async def start_chat() -> None:
    config = load_config()
    cl.user_session.set("config", config)
    cl.user_session.set(HTTP_VERBOSE_STATE_KEY, False)
    http_debug.set_verbose(False)
    values = await cl.ChatSettings(settings_tabs(config)).send()
    settings = session_settings(config, values)
    cl.user_session.set("session_id", context.session.id)
    session = cl.user_session.get("session")
    if isinstance(session, ChatSession):
        if cl.user_session.get("message_blocks") is None:
            cl.user_session.set("message_blocks", [])
        await generation.reconcile_blocks(session)
    else:
        session = _session_for(config, settings)
        cl.user_session.set("generation_active", False)
        cl.user_session.set("message_blocks", [])
    platform = platform_settings(config, values)
    cl.user_session.set("settings", settings)
    cl.user_session.set("session", session)
    cl.user_session.set("settings_draft", _settings_draft(settings, platform))
    save_session_settings(config, settings)
    if settings.frontend.model is None:
        await ui.toast("没有可用的平台或模型，请在设置的“平台管理”中配置。", "warning")


@cl.on_settings_edit
async def edit_settings(values: JsonObject) -> None:
    config = cl.user_session.get("config")
    if not isinstance(config, AppConfig):
        config = load_config()
        cl.user_session.set("config", config)
    settings = session_settings(config, values)
    platform = platform_settings(config, values)
    current = _settings_draft(settings, platform)
    previous = cl.user_session.get("settings_draft")
    if previous == current:
        return
    cl.user_session.set("settings_draft", current)
    await cl.ChatSettings(
        settings_tabs(
            config,
            values,
            reset_platform=previous is not None and previous[2:] != current[2:],
        )
    ).refresh()


@cl.on_settings_update
async def update_settings(values: JsonObject) -> None:
    config = cl.user_session.get("config")
    if not isinstance(config, AppConfig):
        config = load_config()
        cl.user_session.set("config", config)
    apply_platform_settings(config, platform_settings(config, values))
    settings = session_settings(config, values)
    current_session = cl.user_session.get("session")
    if isinstance(current_session, ChatSession):
        runtime = build_runtime(config, settings)
        await current_session.reconfigure(
            runtime,
            settings.frontend.streaming,
            settings.frontend.preset,
        )
        current_session.set_nickname(settings.nickname)
        session = current_session
    else:
        session = _session_for(config, settings)
    cl.user_session.set("settings", settings)
    cl.user_session.set("session", session)
    cl.user_session.set("settings_draft", _settings_draft(settings, platform_settings(config)))
    save_session_settings(config, settings)
    await cl.ChatSettings(settings_tabs(config)).refresh()


def _on_message_with_guard(
    handler: Callable[[cl.Message], Awaitable[None]],
) -> Callable[[cl.Message], Awaitable[None]]:
    cl.on_message(handler)
    registered = chainlit_config.code.on_message
    assert registered is not None

    async def guarded(message: cl.Message | None) -> None:
        if message is None:
            logger.warning("Rejected edit for a missing message")
            await ui.toast("消息已失效，请刷新聊天后重试，或重新发送消息。", "error")
            return
        await registered(message)

    # Chainlit 2.11.1 dereferences message.id before user callbacks, so guard its internal hook.
    chainlit_config.code.on_message = guarded
    return handler


@_on_message_with_guard
async def handle_message(message: cl.Message) -> None:
    prompt = (message.content or "").strip()
    attachments = ui.image_attachments(message.elements)
    if prompt.startswith("/") and not attachments:
        await _handle_command(message, prompt)
        return
    if prompt or attachments:
        await generation.run(
            GenerationIntent("send", prompt, tuple(attachments)),
            message,
        )


async def _handle_command(message: cl.Message, prompt: str) -> None:
    session = cl.user_session.get("session")
    if not isinstance(session, ChatSession):
        await ui.toast("会话未初始化，请重新打开聊天。", "error")
        return
    message_blocks = cl.user_session.get("message_blocks") or []
    result = await process_command(
        session,
        prompt,
        cl.user_session.get(HTTP_VERBOSE_STATE_KEY, False),
    )
    if result.debug_output is not None:
        http_debug.write(result.debug_output)
    if result.message:
        await ui.toast(result.message)
    if result.verbose_enabled is not None:
        http_debug.set_verbose(result.verbose_enabled)
        cl.user_session.set(HTTP_VERBOSE_STATE_KEY, result.verbose_enabled)
    if result.generation is not None:
        message.content = result.generation.prompt
        await message.update()
        await generation.run(result.generation, message)
        return
    messages = session.conversation.messages()
    await ui.truncate_blocks(message_blocks, len(messages))
    if prompt.startswith("/reply") and messages:
        if len(message_blocks) < len(messages):
            reply = ui.MessageBlock(cl.Message(content=messages[-1].content), sent=False)
            reply.message.parent_id = message_blocks[-1].message.id
            await reply.message.send()
            reply.sent = True
            message_blocks.append(reply)
            await ui.set_reply_actions(reply)
        elif message_blocks:
            message_blocks[-1].message.content = messages[-1].content
            await message_blocks[-1].message.update()
    await message.remove()
    cl.user_session.set("message_blocks", message_blocks)


@cl.action_callback(ui.REGENERATE_ACTION)
async def regenerate_reply(action: cl.Action) -> None:
    await _run_action_generation(
        GenerationIntent("regenerate"),
        action.payload.get("message_id"),
    )


@cl.action_callback(ui.CONTINUE_ACTION)
async def continue_reply(action: cl.Action) -> None:
    await _run_action_generation(
        GenerationIntent("continue", CONTINUE_PROMPT),
        action.payload.get("message_id"),
    )


async def _run_action_generation(intent: GenerationIntent, message_id: str | None) -> None:
    await context.emitter.task_start()
    try:
        await generation.run(intent, action_message_id=message_id)
    finally:
        await context.emitter.task_end()


@cl.on_stop
async def stop_generation() -> None:
    for message in reversed(chat_context.get()):
        if message.content == "Task manually stopped.":
            await message.remove()
    session = cl.user_session.get("session")
    if isinstance(session, ChatSession):
        generation_jobs.cancel(session)
        session.cancel()
        cl.user_session.set("generation_active", False)
    await ui.toast("已停止生成。")


@cl.on_chat_end
async def end_chat() -> None:
    if context.session.to_clear:
        session = cl.user_session.get("session")
        cl.user_session.set("session", None)
        if isinstance(session, ChatSession):
            generation_jobs.clear(context.session.id, session)
            await session.aclose()
        else:
            generation_jobs.clear(context.session.id)


def _session_for(config: AppConfig, settings: SessionSettings) -> ChatSession:
    runtime = build_runtime(config, settings)
    session = ChatSession(
        settings.nickname or DEFAULT_NICKNAME,
        settings.frontend.streaming,
        runtime=runtime,
    )
    session.load_preset(settings.frontend.preset)
    return session


def _settings_draft(
    settings: SessionSettings, platform: PlatformSettings
) -> tuple[str, str, str, str | None]:
    return (
        settings.frontend.platform,
        "",
        platform.action,
        platform.platform,
    )
