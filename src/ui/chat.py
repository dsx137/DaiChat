from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path

import chainlit as cl
from chainlit.context import context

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


def image_attachments(elements: list | None) -> list[Attachment]:
    attachments: list[Attachment] = []
    for element in elements or []:
        path = getattr(element, "path", None)
        mime_type = getattr(element, "mime", "") or ""
        if not path or not mime_type.startswith("image/"):
            continue
        try:
            data = Path(str(path)).read_bytes()
        except OSError:
            continue
        attachments.append(
            Attachment(getattr(element, "name", None) or "image", mime_type, data)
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
    previous_steps = len(block.steps)
    try:
        async for event in events:
            if event.kind != "thinking" and step is not None:
                await stack.aclose()
                stack = AsyncExitStack()
                step = None
            match event.kind:
                case "text":
                    if not block.sent:
                        await block.message.send()
                        block.sent = True
                    await block.message.stream_token(event.content)
                case "thinking":
                    if step is None:
                        step = await stack.enter_async_context(
                            cl.Step(name="思考", type="llm", show_input=False)
                        )
                        block.steps.append(step)
                    await step.stream_token(event.content)
                case "notice":
                    await cl.Message(
                        content=event.content, type="system_message"
                    ).send()
                case "warning":
                    await toast(event.content, "warning")
    except BaseException:
        await stack.aclose()
        stack = AsyncExitStack()
        for item in reversed(block.steps[previous_steps:]):
            await item.remove()
        del block.steps[previous_steps:]
        raise
    finally:
        await stack.aclose()
