from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import chainlit as cl

from src.core.chat import Attachment, ChatSession, ProviderError, Role
from src.core.commands import GenerationIntent
from src.ui import chat as ui


@dataclass(frozen=True, slots=True)
class GenerationRun:
    reply: ui.MessageBlock
    prompt: str
    attachments: list[Attachment]
    continuing: bool


async def run(
    intent: GenerationIntent,
    source: cl.Message | None = None,
    action_message_id: object | None = None,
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
    history_before_generation = len(session.history)
    cl.user_session.set("generation_active", True)
    try:
        await ui.render_events(
            session.events(
                generation.prompt,
                generation.attachments,
                generation.continuing,
            ),
            generation.reply,
        )
    except ProviderError as error:
        await ui.toast(f"模型请求失败：{error}", "error")
    finally:
        if (
            not generation.continuing
            and len(session.history) > history_before_generation
            and session.history[-1].role is Role.ASSISTANT
        ):
            message_blocks.append(generation.reply)
        while len(message_blocks) > len(session.history):
            await message_blocks.pop(0).remove()
        if generation.reply.sent or (
            not generation.continuing
            and len(session.history) > history_before_generation
            and session.history[-1].role is Role.ASSISTANT
        ):
            if not generation.reply.sent:
                await generation.reply.message.send()
                generation.reply.sent = True
            await ui.set_reply_actions(generation.reply)
        cl.user_session.set("message_blocks", message_blocks)
        cl.user_session.set("generation_active", False)


async def _prepare(
    intent: GenerationIntent,
    session: ChatSession,
    message_blocks: list[ui.MessageBlock],
    source: cl.Message | None,
    action_message_id: object | None,
) -> GenerationRun | None:
    match intent.mode:
        case "send":
            if source is None or not (intent.prompt or intent.attachments):
                return None
            edited_source_index = _edited_source_index(source, message_blocks, session)
            if edited_source_index is not None:
                session.truncate_history(edited_source_index)
                await ui.truncate_blocks(message_blocks, edited_source_index + 1)
            else:
                while len(message_blocks) > len(session.history):
                    await message_blocks.pop(0).remove()
            reuse_source = edited_source_index is not None
            if not reuse_source:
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
    action_message_id: object | None,
) -> GenerationRun | None:
    index = (
        _reply_index(message_blocks, action_message_id)
        if action_message_id is not None
        else next(
            (
                item_index
                for item_index in range(len(session.history) - 1, -1, -1)
                if session.history[item_index].role is Role.USER
            ),
            None,
        )
    )
    if index is None:
        await ui.toast(
            (
                "找不到要重新生成的回复。"
                if action_message_id is not None
                else "No user message to regenerate."
            ),
            "error",
        )
        return None
    user_index = index - 1 if action_message_id is not None else index
    if (
        user_index < 0
        or index >= len(session.history)
        or session.history[user_index].role is not Role.USER
    ):
        await ui.toast("该回复已不在当前对话分支中。", "error")
        return None
    if (
        action_message_id is not None
        and session.history[index].role is not Role.ASSISTANT
    ):
        await ui.toast("该回复已不在当前对话分支中。", "error")
        return None
    user_message = session.history[user_index]
    session.truncate_history(user_index)
    await ui.truncate_blocks(message_blocks, user_index + 1)
    return GenerationRun(
        ui.MessageBlock(cl.Message(content=""), sent=False),
        user_message.content if action_message_id is not None else intent.prompt,
        list(
            user_message.attachments
            if action_message_id is not None
            else intent.attachments
        ),
        False,
    )


async def _prepare_continuation(
    intent: GenerationIntent,
    session: ChatSession,
    message_blocks: list[ui.MessageBlock],
    action_message_id: object | None,
) -> GenerationRun | None:
    index = (
        _reply_index(message_blocks, action_message_id)
        if action_message_id is not None
        else len(session.history) - 1
    )
    if (
        index is None
        or index < 0
        or index >= len(session.history)
        or session.history[index].role is not Role.ASSISTANT
    ):
        await ui.toast(
            (
                "找不到要继续生成的回复。"
                if action_message_id is not None
                else "No assistant message to continue."
            ),
            "error",
        )
        return None
    session.truncate_history(index + 1)
    await ui.truncate_blocks(message_blocks, index + 1)
    return GenerationRun(message_blocks[index], intent.prompt, [], True)


def _reply_index(message_blocks: list[ui.MessageBlock], message_id: object) -> int | None:
    if not isinstance(message_id, str):
        return None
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
    session: ChatSession,
) -> int | None:
    if source is None:
        return None
    index = _reply_index(message_blocks, source.id)
    if index is None or index >= len(session.history):
        return None
    return index if session.history[index].role is Role.USER else None
