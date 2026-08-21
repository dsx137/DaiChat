from __future__ import annotations

import chainlit as cl
from chainlit.chat_context import chat_context
from chainlit.context import context

from src.core.chat import ChatSession, Provider
from src.core.commands import CONTINUE_PROMPT, GenerationIntent, process_command
from src.infrastructure import http_debug
from src.infrastructure.config import (
    DEFAULT_NICKNAME,
    PlatformConfig,
    PlatformSettings,
    SessionSettings,
    apply_mods,
    apply_platform_settings,
    load_config,
    save_session_settings,
)
from src.providers.claude import ClaudeProvider
from src.providers.gemini import GeminiProvider
from src.providers.openai import OpenAIProvider
from src.tools.dice import ROLL_DICE_TOOL
from src.ui import chat as ui
from src.ui import generation
from src.ui.settings import first_model, resolve_model, settings_tabs


HTTP_VERBOSE_STATE_KEY = "http_verbose_enabled"


@cl.on_chat_start
async def start_chat() -> None:
    config = load_config()
    cl.user_session.set("config", config)
    cl.user_session.set(
        "settings_draft",
        (config.model.platform, "edit", config.model.platform),
    )
    cl.user_session.set(HTTP_VERBOSE_STATE_KEY, False)
    cl.user_session.set("generation_active", False)
    http_debug.set_verbose(False)
    initial = SessionSettings.model_validate(await cl.ChatSettings(settings_tabs(config)).send())
    selected = resolve_model(config, initial.platform, initial.model) or first_model(config)
    if selected is None:
        await ui.toast("没有可用的平台或模型，请在设置的“平台管理”中配置。", "warning")
        return
    platform_name, model = selected
    platform = config.platforms[platform_name]
    settings = initial.model_copy(update={"model": model, "platform": platform_name})
    config.model.platform = platform_name
    session = _session_for(platform, settings)
    save_session_settings(config, settings)
    cl.user_session.set("session", session)
    cl.user_session.set("message_blocks", [])
    if not platform.api_key:
        await ui.toast(
            f"平台 **{platform_name}** 尚未配置 API Key；请在设置的“平台管理”中填写。",
            "warning",
        )


@cl.on_settings_edit
async def edit_settings(values: dict[str, object]) -> None:
    config = cl.user_session.get("config") or load_config()
    previous = cl.user_session.get("settings_draft")
    platform = PlatformSettings.model_validate(values)
    current = values.get("platform"), platform.action, platform.platform
    cl.user_session.set("settings_draft", current)
    if previous == current:
        return
    await cl.ChatSettings(
        settings_tabs(
            config,
            values,
            reset_platform=previous is not None and previous[1:] != current[1:],
        )
    ).refresh()


@cl.on_settings_update
async def update_settings(values: dict[str, object]) -> None:
    config = cl.user_session.get("config") or load_config()
    current_session = cl.user_session.get("session")
    session = current_session if isinstance(current_session, ChatSession) else None
    apply_platform_settings(config, PlatformSettings.model_validate(values))
    settings = SessionSettings.model_validate(values)
    selected = resolve_model(config, settings.platform, settings.model) or first_model(config)
    if selected is None:
        save_session_settings(config, settings.model_copy(update={"model": None}))
    else:
        platform_name, model = selected
        platform = config.platforms[platform_name]
        resolved = settings.model_copy(update={"model": model, "platform": platform_name})
        config.model.platform = platform_name
        if session is None:
            session = _session_for(platform, resolved)
        else:
            await session.reconfigure(
                _provider_for(platform, resolved),
                resolved.streaming,
                [ROLL_DICE_TOOL] if resolved.dice else [],
                apply_mods(resolved.preset or "", resolved.mods),
            )
            session.set_nickname(resolved.nickname)
        save_session_settings(config, resolved)
        cl.user_session.set("session", session)
    await cl.ChatSettings(settings_tabs(config)).refresh()


@cl.on_message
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
    result = process_command(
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
    await ui.truncate_blocks(message_blocks, len(session.history))
    if prompt.startswith("/reply") and session.history and message_blocks:
        message_blocks[-1].message.content = session.history[-1].content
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
        session.cancel()
    await ui.toast("已停止生成。")


@cl.on_chat_end
async def end_chat() -> None:
    session = cl.user_session.get("session")
    if isinstance(session, ChatSession):
        await session.aclose()


def _provider_for(platform: PlatformConfig, settings: SessionSettings) -> Provider:
    model = settings.model or ""
    match platform.channel.casefold():
        case "openai":
            return OpenAIProvider(platform.api_key, model, platform.base_url, settings.thinking)
        case "gemini":
            return GeminiProvider(platform.api_key, model, platform.base_url, settings.thinking)
        case "claude":
            return ClaudeProvider(platform.api_key, model, platform.base_url, settings.thinking)
        case channel:
            raise ValueError(f"Unsupported channel: {channel}")


def _session_for(platform: PlatformConfig, settings: SessionSettings) -> ChatSession:
    session = ChatSession(
        _provider_for(platform, settings),
        DEFAULT_NICKNAME,
        settings.streaming,
        [ROLL_DICE_TOOL] if settings.dice else [],
    )
    session.load_preset(apply_mods(settings.preset or "", settings.mods))
    session.set_nickname(settings.nickname)
    return session
