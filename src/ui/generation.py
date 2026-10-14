from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import chainlit as cl

from src.core.chat import ChatSession, ProviderError, Role, error_message
from src.core.commands import GenerationIntent
from src.core.messages import Attachment, Message
from src.core.turns import TurnId
from src.ui import chat as ui
from src.ui.generation_jobs import GenerationRequest, GenerationResult, generation_jobs


@dataclass(frozen=True, slots=True)
class GenerationRun:
    reply: ui.MessageBlock
    prompt: str
    attachments: list[Attachment]
    continuing: bool
    replacement_turn_id: TurnId | None = None
    continuation_turn_id: TurnId | None = None
    staged_turn_id: TurnId | None = None
    original_reply_content: str | None = None


def reconcile(session: ChatSession) -> GenerationResult | None:
    job = generation_jobs.get(session)
    if job is None:
        session_id = cl.user_session.get("session_id")
        result = (
            generation_jobs.take_terminal(session_id)
            if isinstance(session_id, str)
            else None
        )
        cl.user_session.set("generation_active", False)
        cl.user_session.set("generation_result", result)
        return result
    cl.user_session.set("generation_active", job.running)
    cl.user_session.set("generation_result", job.result)
    return job.result


async def reconcile_blocks(
    session: ChatSession, *, pending_source: cl.Message | None = None
) -> GenerationResult | None:
    job = generation_jobs.get(session)
    session_id = cl.user_session.get("session_id")
    terminal_session_id = session_id if isinstance(session_id, str) else None
    if job is None:
        result = (
            generation_jobs.terminal(terminal_session_id)
            if terminal_session_id is not None
            else None
        )
        cl.user_session.set("generation_active", False)
    else:
        result = job.result
        cl.user_session.set("generation_active", job.running)
    cl.user_session.set("generation_result", result)
    if result is None:
        return None
    message_blocks = cl.user_session.get("message_blocks")
    if not isinstance(message_blocks, list):
        return result
    messages = session.conversation.messages()
    edited_source_index = _edited_source_index(pending_source, message_blocks, messages)
    reconcile_count = edited_source_index if edited_source_index is not None else len(messages)
    await ui.truncate_blocks(message_blocks, len(messages))
    for index, block in enumerate(message_blocks[:reconcile_count]):
        message = messages[index]
        if block.message.content != message.content:
            block.message.content = message.content
            await block.message.update()
        if message.role is Role.ASSISTANT:
            await ui.set_reply_actions(block)
    while len(message_blocks) < reconcile_count:
        message = messages[len(message_blocks)]
        if message.role is not Role.ASSISTANT:
            break
        block = ui.MessageBlock(cl.Message(content=message.content), sent=False)
        await block.message.send()
        block.sent = True
        message_blocks.append(block)
        await ui.set_reply_actions(block)
    cl.user_session.set("message_blocks", message_blocks)
    if job is None and terminal_session_id is not None:
        generation_jobs.take_terminal(terminal_session_id)
    return result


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
    await reconcile_blocks(session, pending_source=source if intent.mode == "send" else None)
    if not generation_jobs.reserve(session):
        await ui.toast("当前回复仍在生成，请稍后再试。", "warning")
        return
    reserved = True
    try:
        generation = await _prepare(
            intent,
            session,
            message_blocks,
            source,
            action_message_id,
        )
        if generation is None:
            return
        request = GenerationRequest(
            generation.prompt,
            tuple(generation.attachments),
            generation.continuing,
            None,
            generation.continuation_turn_id,
            generation.staged_turn_id,
        )
        session_id = cl.user_session.get("session_id")
        job = generation_jobs.start(
            session,
            request,
            session_id if isinstance(session_id, str) else None,
        )
        assert job is not None
        reserved = False
    finally:
        if reserved:
            generation_jobs.release(session)
    cl.user_session.set("generation_active", True)
    provider_error: ProviderError | None = None
    succeeded = False
    cancelled = False
    previous_steps = len(generation.reply.steps)
    try:
        await ui.render_events(job.subscribe(), generation.reply)
        result = job.result
        if result is not None:
            match result.status:
                case "running":
                    raise AssertionError("completed renderer has a running job")
                case "succeeded":
                    succeeded = True
                case "cancelled":
                    cancelled = True
                case "failed":
                    error = result.error
                    assert error is not None
                    raise error
                case unreachable:
                    assert_never(unreachable)
    except ProviderError as error:
        provider_error = error
        await ui.toast(f"模型请求失败：{error_message(error)}", "error")
    finally:
        messages = session.conversation.messages()
        failed = provider_error is not None or (
            not succeeded and not cancelled and not generation.reply.sent
        )
        assistant_turn_id = (
            generation.continuation_turn_id
            if generation.continuing
            else generation.staged_turn_id
        )
        assistant_index = next(
            (
                index
                for index, message in enumerate(messages)
                if message.role is Role.ASSISTANT
                and message.metadata.get("turn_id") == assistant_turn_id
            ),
            None,
        )
        cancelled_without_reply = assistant_index is None or (
            generation.continuing
            and generation.original_reply_content is not None
            and messages[assistant_index].content == generation.original_reply_content
        )
        if cancelled and cancelled_without_reply:
            for step in reversed(generation.reply.steps[previous_steps:]):
                await step.remove()
            del generation.reply.steps[previous_steps:]
        if assistant_index is None:
            if generation.reply in message_blocks:
                message_blocks.remove(generation.reply)
                await generation.reply.remove()
            elif generation.reply.sent:
                await generation.reply.remove()
        else:
            if not generation.continuing and generation.reply not in message_blocks:
                message_blocks.append(generation.reply)
            expected_content = messages[assistant_index].content
            if generation.reply.message.content != expected_content:
                generation.reply.message.content = expected_content
            if generation.reply.sent:
                await generation.reply.message.update()
            else:
                await generation.reply.message.send()
                generation.reply.sent = True
            if not failed:
                await ui.set_reply_actions(generation.reply)
        if failed and provider_error is None:
            await ui.toast("模型请求失败：Empty response from chat", "error")
        await ui.truncate_blocks(message_blocks, len(messages))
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
                staged_turn_id = await session.stage_user_request(
                    intent.prompt,
                    intent.attachments,
                    _turn_id(messages, edited_source_index),
                )
                await ui.truncate_blocks(message_blocks, edited_source_index + 1)
                user_message = message_blocks[edited_source_index].message
                user_message.content = intent.prompt
                user_message.elements = source.elements
                await user_message.update()
                return GenerationRun(
                    ui.MessageBlock(cl.Message(content=""), sent=False),
                    intent.prompt,
                    list(intent.attachments),
                    False,
                    staged_turn_id=staged_turn_id,
                )
            await ui.truncate_blocks(message_blocks, len(messages))
            staged_turn_id = await session.stage_user_request(
                intent.prompt, intent.attachments
            )
            message_blocks.append(ui.MessageBlock(source))
            return GenerationRun(
                ui.MessageBlock(cl.Message(content=""), sent=False),
                intent.prompt,
                list(intent.attachments),
                False,
                staged_turn_id=staged_turn_id,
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
    staged_turn_id = await session.stage_user_request(
        user_message.content,
        user_message.attachments,
        _turn_id(messages, user_index),
    )
    await ui.truncate_blocks(message_blocks, user_index + 1)
    return GenerationRun(
        ui.MessageBlock(cl.Message(content=""), sent=False),
        user_message.content,
        list(user_message.attachments),
        False,
        staged_turn_id=staged_turn_id,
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
    return GenerationRun(
        message_blocks[index],
        intent.prompt,
        [],
        True,
        continuation_turn_id=_turn_id(messages, index),
        original_reply_content=messages[index].content,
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
