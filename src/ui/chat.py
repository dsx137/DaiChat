from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import assert_never

import chainlit as cl
from chainlit.context import context
from chainlit.element import Element

from src.core.chat import Attachment, StreamEvent

REGENERATE_ACTION = "regenerate_reply"
CONTINUE_ACTION = "continue_reply"


@dataclass(slots=True)
class MessageBlock:
    message: cl.Message
    sent: bool = True
    steps: list[cl.Step] = field(default_factory=list)

    async def remove(self) -> None:
        for step in reversed(self.steps):
            await step.remove()
        await self.message.remove()


async def set_reply_actions(block: MessageBlock) -> None:
    if block.message.actions:
        await block.message.remove_actions()
    block.message.actions = [
        cl.Action(
            name=REGENERATE_ACTION,
            label="重新生成",
            icon="refresh-cw",
            payload={"message_id": block.message.id},
        ),
        cl.Action(
            name=CONTINUE_ACTION,
            label="继续生成",
            icon="step-forward",
            payload={"message_id": block.message.id},
        ),
    ]
    if block.sent:
        await block.message.update()


async def toast(message: str, type: str = "info") -> None:
    await context.emitter.send_toast(message, type)


def image_attachments(elements: list[Element] | None) -> list[Attachment]:
    attachments: list[Attachment] = []
    for element in elements or []:
        path = element.path
        mime_type = element.mime or ""
        if not path or not mime_type.startswith("image/"):
            continue
        try:
            data = Path(str(path)).read_bytes()
        except OSError:
            continue
        attachments.append(
            Attachment(element.name or "image", mime_type, data)
        )
    return attachments


async def truncate_blocks(message_blocks: list[MessageBlock], keep: int) -> None:
    while len(message_blocks) > keep:
        await message_blocks.pop().remove()


async def render_events(
    events: AsyncIterator[StreamEvent], block: MessageBlock
) -> None:
    stack = AsyncExitStack()
    step: cl.Step | None = None
    step_kind: str | None = None
    previous_steps = len(block.steps)
    try:
        async for event in events:
            match event.kind:
                case "text":
                    if step is not None:
                        await stack.aclose()
                        stack = AsyncExitStack()
                        step = None
                        step_kind = None
                    if not block.sent:
                        await block.message.send()
                        block.sent = True
                    await block.message.stream_token(event.content)
                case "thinking":
                    if step_kind != "thinking":
                        if step is not None:
                            await stack.aclose()
                            stack = AsyncExitStack()
                        step = await stack.enter_async_context(
                            cl.Step(name="思考", type="llm", show_input=False)
                        )
                        block.steps.append(step)
                        step_kind = "thinking"
                    await step.stream_token(event.content)
                case "step_start":
                    if step is not None:
                        await stack.aclose()
                        stack = AsyncExitStack()
                    step = await stack.enter_async_context(
                        cl.Step(
                            name=event.content,
                            type="tool",
                            show_input=False,
                            default_open=True,
                        )
                    )
                    block.steps.append(step)
                    step_kind = "stage"
                case "step_output":
                    if step_kind != "stage":
                        if step is not None:
                            await stack.aclose()
                            stack = AsyncExitStack()
                        step = await stack.enter_async_context(
                            cl.Step(name="步骤", type="tool", show_input=False)
                        )
                        block.steps.append(step)
                        step_kind = "stage"
                    await step.stream_token(event.content)
                case "notice":
                    if step is not None:
                        await stack.aclose()
                        stack = AsyncExitStack()
                        step = None
                        step_kind = None
                    await cl.Message(
                        content=event.content, type="system_message"
                    ).send()
                case "warning":
                    if step is not None:
                        await stack.aclose()
                        stack = AsyncExitStack()
                        step = None
                        step_kind = None
                    await toast(event.content, "warning")
                case unreachable:
                    assert_never(unreachable)
    except BaseException:
        await stack.aclose()
        stack = AsyncExitStack()
        for item in reversed(block.steps[previous_steps:]):
            await item.remove()
        del block.steps[previous_steps:]
        raise
    finally:
        await stack.aclose()
