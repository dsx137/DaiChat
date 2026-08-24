from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import chainlit as cl

from src.core.chat import ChatSession, ProviderError, Role
from src.core.commands import GenerationIntent
from src.core.messages import Attachment, Message
from src.core.turns import TurnId
from src.ui import chat as ui


@dataclass(frozen=True, slots=True)
class GenerationRun:
    reply: ui.MessageBlock
    prompt: str
    attachments: list[Attachment]
    continuing: bool
    replacement_turn_id: TurnId | None = None
    continuation_turn_id: TurnId | None = None


async def run(
    intent: GenerationIntent,
    source: cl.Message | None = None,
    action_message_id: str | None = None,
) -> None:
    session = cl.user_session.get("session")
    message_blocks = cl.user_session.get("message_blocks") or []
    if not isinstance(session, ChatSession):
        await ui.toast("会话未初始化，请重新打开聊天。", "error")
        return
    if cl.user_session.get("generation_active", False):
        await ui.toast("当前回复仍在生成，请稍后再试。", "warning")
        return
    generation = await _prepare(
        intent,
        session,
        message_blocks,
        source,
        action_message_id,
    )
    if generation is None:
        return
    cl.user_session.set("generation_active", True)
    provider_error: ProviderError | None = None
    try:
        await ui.render_events(
            session.events(
                generation.prompt,
                generation.attachments,
                generation.continuing,
                replacement_turn_id=generation.replacement_turn_id,
                continuation_turn_id=generation.continuation_turn_id,
            ),
            generation.reply,
        )
    except ProviderError as error:
        provider_error = error
        await cl.Message(
            content=(
                f"模型请求失败：{error}\n"
                "请在运行配置中设置前端平台、模型和 API Key，然后重试。"
            ),
            type="system_message",
        ).send()
        await ui.toast(f"模型请求失败：{error}", "error")
    finally:
        messages = session.conversation.messages()
        failed = provider_error is not None or not generation.reply.sent
        if failed:
            if generation.reply in message_blocks:
                message_blocks.remove(generation.reply)
                await generation.reply.remove()
            elif generation.reply.sent:
                await generation.reply.remove()
            if provider_error is None:
                await ui.toast("模型请求失败：Empty response from chat", "error")
        else:
            if not generation.continuing and generation.reply not in message_blocks:
                message_blocks.append(generation.reply)
            while len(message_blocks) > len(messages):
                await message_blocks.pop(0).remove()
            await ui.set_reply_actions(generation.reply)
        cl.user_session.set("message_blocks", message_blocks)
        cl.user_session.set("generation_active", False)


async def _prepare(
    intent: GenerationIntent,
    session: ChatSession,
    message_blocks: list[ui.MessageBlock],
    source: cl.Message | None,
    action_message_id: str | None,
) -> GenerationRun | None:
    messages = session.conversation.messages()
    match intent.mode:
        case "send":
            if source is None or not (intent.prompt or intent.attachments):
                return None
            edited_source_index = _edited_source_index(source, message_blocks, messages)
            if edited_source_index is not None:
                await ui.truncate_blocks(message_blocks, edited_source_index + 1)
                return GenerationRun(
                    ui.MessageBlock(cl.Message(content=""), sent=False),
                    intent.prompt,
                    list(intent.attachments),
                    False,
                    _turn_id(messages, edited_source_index),
                )
            while len(message_blocks) > len(messages):
                await message_blocks.pop(0).remove()
            message_blocks.append(ui.MessageBlock(source))
            return GenerationRun(
                ui.MessageBlock(cl.Message(content=""), sent=False),
                intent.prompt,
                list(intent.attachments),
                False,
            )
        case "regenerate":
            return await _prepare_regeneration(
                intent,
                session,
                message_blocks,
                action_message_id,
            )
        case "continue":
            return await _prepare_continuation(
                intent,
                session,
                message_blocks,
                action_message_id,
            )
        case unreachable:
            assert_never(unreachable)


async def _prepare_regeneration(
    intent: GenerationIntent,
    session: ChatSession,
    message_blocks: list[ui.MessageBlock],
    action_message_id: str | None,
) -> GenerationRun | None:
    messages = session.conversation.messages()
    index = (
        _reply_index(message_blocks, action_message_id)
        if action_message_id is not None
        else next(
            (
                item_index
                for item_index in range(len(messages) - 1, -1, -1)
                if messages[item_index].role is Role.USER
            ),
            None,
        )
    )
    if index is None:
        await ui.toast("找不到要重新生成的回复。", "error")
        return None
    user_index = index - 1 if action_message_id is not None else index
    if (
        user_index < 0
        or index >= len(messages)
        or messages[user_index].role is not Role.USER
    ):
        await ui.toast("该回复已不在当前对话分支中。", "error")
        return None
    if action_message_id is not None and messages[index].role is not Role.ASSISTANT:
        await ui.toast("该回复已不在当前对话分支中。", "error")
        return None
    user_message = messages[user_index]
    await ui.truncate_blocks(message_blocks, user_index + 1)
    return GenerationRun(
        ui.MessageBlock(cl.Message(content=""), sent=False),
        user_message.content if action_message_id is not None else intent.prompt,
        list(user_message.attachments if action_message_id is not None else intent.attachments),
        False,
        _turn_id(messages, user_index),
    )


async def _prepare_continuation(
    intent: GenerationIntent,
    session: ChatSession,
    message_blocks: list[ui.MessageBlock],
    action_message_id: str | None,
) -> GenerationRun | None:
    messages = session.conversation.messages()
    index = (
        _reply_index(message_blocks, action_message_id)
        if action_message_id is not None
        else len(messages) - 1
    )
    if (
        index is None
        or index < 0
        or index >= len(messages)
        or messages[index].role is not Role.ASSISTANT
    ):
        await ui.toast("找不到要继续生成的回复。", "error")
        return None
    await ui.truncate_blocks(message_blocks, index + 1)
    return GenerationRun(
        message_blocks[index],
        intent.prompt,
        [],
        True,
        continuation_turn_id=_turn_id(messages, index),
    )


def _reply_index(message_blocks: list[ui.MessageBlock], message_id: str) -> int | None:
    return next(
        (
            index
            for index, block in enumerate(message_blocks)
            if block.message.id == message_id
        ),
        None,
    )


def _edited_source_index(
    source: cl.Message | None,
    message_blocks: list[ui.MessageBlock],
    messages: tuple[Message, ...],
) -> int | None:
    if source is None:
        return None
    index = _reply_index(message_blocks, source.id)
    if index is None or index >= len(messages):
        return None
    return index if messages[index].role is Role.USER else None


def _turn_id(messages: tuple[Message, ...], index: int) -> TurnId:
    return TurnId(messages[index].metadata["turn_id"])
