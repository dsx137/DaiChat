from __future__ import annotations

import unittest
from collections.abc import Sequence
from typing import Literal, assert_never
from unittest.mock import patch

import anyio
import chainlit as cl
from chainlit.chat_context import chat_context
from chainlit.context import ChainlitContext, context_var
from chainlit.element import ElementDict
from chainlit.emitter import BaseChainlitEmitter
from chainlit.session import HTTPSession
from chainlit.step import StepDict
from chainlit.user_session import user_sessions
from pydantic_ai import Agent
from pydantic_ai.messages import (
    BinaryContent, ModelMessage, ModelRequest, ModelResponse, TextPart, UserContent, UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits

from src.core.chat import Attachment, ChatSession, ProviderError
from src.core.commands import GenerationIntent
from src.infrastructure.runtime import StageAgents, TurnRuntime
from src.ui import chat as ui
from src.ui import generation
from src.ui.generation_jobs import GenerationJobs, GenerationResult


class RecordingEmitter(BaseChainlitEmitter):
    def __init__(self, session: HTTPSession) -> None:
        super().__init__(session)
        self.visible: dict[str, str] = {}
        self.events: list[tuple[str, str, str]] = []
        self.elements: list[ElementDict] = []

    async def send_step(self, step_dict: StepDict) -> None:
        self.visible[step_dict["id"]] = step_dict["output"]
        self.events.append(("send", step_dict["id"], step_dict["output"]))

    async def update_step(self, step_dict: StepDict) -> None:
        self.visible[step_dict["id"]] = step_dict["output"]
        self.events.append(("update", step_dict["id"], step_dict["output"]))

    async def delete_step(self, step_dict: StepDict) -> None:
        self.visible.pop(step_dict["id"], None)
        self.events.append(("delete", step_dict["id"], step_dict["output"]))

    async def stream_start(self, step_dict: StepDict) -> None:
        self.visible[step_dict["id"]] = step_dict["output"]

    async def send_element(self, element_dict: ElementDict) -> None:
        self.elements.append(element_dict)


class EditedRequestDisplayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.ws = HTTPSession(id=self.id(), client_type="webapp")
        self.emitter = RecordingEmitter(self.ws)
        self.context_token = context_var.set(ChainlitContext(self.ws, self.emitter))
        self.jobs = GenerationJobs()
        self.enterContext(patch.object(generation, "generation_jobs", self.jobs))
        self.requests: list[list[ModelMessage]] = []
        self.provider_fails = False
        self.started = anyio.Event()
        self.release: anyio.Event | None = None

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            self.requests.append(messages)
            self.started.set()
            if self.release is not None:
                await self.release.wait()
            if self.provider_fails:
                raise ProviderError("isolated provider failure")
            return ModelResponse(parts=[TextPart("reply")])

        self.session = ChatSession(
            "Tester", False,
            runtime=TurnRuntime(stage_agents=StageAgents(
                chatter=Agent(FunctionModel(respond)), chatter_limits=UsageLimits(),
            )),
        )
        self.attachment = Attachment("original.png", "image/png", b"original-image")
        self.image = cl.Image(
            name=self.attachment.filename, mime=self.attachment.mime_type,
            url="https://example.invalid/original.png", chainlit_key="original-file",
        )
        self.blocks: list[ui.MessageBlock] = []
        cl.user_session.set("session", self.session)
        cl.user_session.set("session_id", self.ws.id)
        cl.user_session.set("message_blocks", self.blocks)

    async def asyncTearDown(self) -> None:
        self.jobs.clear_all()
        await self.session.aclose()
        chat_context.clear()
        user_sessions.pop(self.ws.id, None)
        context_var.reset(self.context_token)

    async def seed(
        self, *, earlier: bool = False, failed: bool = False, prefix: bool = False
    ) -> None:
        self.session.conversation.clear()
        self.blocks.clear()
        chat_context.clear()
        if prefix:
            turn_id = self.session.conversation.append_user("prefix")
            self.session.conversation.append_assistant(turn_id, "prefix reply")
            user = cl.Message(content="prefix", type="user_message")
            reply = cl.Message(content="prefix reply")
            for message in (user, reply):
                await message.send()
                self.blocks.append(ui.MessageBlock(message))
        self.source_index = len(self.blocks)
        self.source = cl.Message(content="original", type="user_message", elements=[self.image])
        turn_id = self.session.conversation.append_user("original", [self.attachment])
        await self.source.send()
        self.blocks.append(ui.MessageBlock(self.source))
        if not failed:
            self.session.conversation.append_assistant(turn_id, "old reply")
            reply = cl.Message(content="old reply")
            await reply.send()
            self.blocks.append(ui.MessageBlock(reply))
        if earlier:
            turn_id = self.session.conversation.append_user("suffix")
            self.session.conversation.append_assistant(turn_id, "suffix reply")
            for text, message_type in (("suffix", "user_message"), ("suffix reply", "assistant_message")):
                message = cl.Message(content=text, type=message_type)
                await message.send()
                self.blocks.append(ui.MessageBlock(message))
        self.jobs._terminal[self.ws.id] = GenerationResult("failed" if failed else "succeeded")
        self.emitter.events.clear()

    async def edit(self, text: str = "edited") -> None:
        self.source.content = text
        await self.source.update()
        for block in self.blocks[self.source_index + 1:]:
            await block.message.remove()
        await generation.run(GenerationIntent("send", text.strip(), (self.attachment,)), self.source)

    def assert_edited(self, text: str = "edited") -> None:
        self.assertEqual(self.emitter.visible[self.source.id], text)
        self.assertEqual(self.source.content, text)
        self.assertEqual(self.session.conversation.messages()[self.source_index].content, text)
        self.assertIs(self.blocks[self.source_index].message, self.source)
        self.assertNotIn(("update", self.source.id, "original"), self.emitter.events)

    def request_content(self, message: ModelMessage) -> Sequence[UserContent]:
        assert isinstance(message, ModelRequest)
        part = message.parts[0]
        assert isinstance(part, UserPromptPart)
        assert not isinstance(part.content, str)
        return part.content

    async def test_latest_earlier_and_failed_first_edits_keep_visible_request(self) -> None:
        for earlier, failed, prefix in (
            (False, False, False), (True, False, False), (False, True, False), (False, False, True),
        ):
            with self.subTest(earlier=earlier, failed=failed, prefix=prefix):
                await self.seed(earlier=earlier, failed=failed, prefix=prefix)
                await self.edit()
                self.assert_edited()
                self.assertEqual(len(self.blocks), self.source_index + 2)
                self.assertEqual(self.request_content(self.requests[-1][-1])[0], "edited")
                if prefix:
                    self.assertEqual(self.session.conversation.messages()[0].content, "prefix")
                    self.assertEqual(self.emitter.visible[self.blocks[0].message.id], "prefix")

    async def test_edit_never_updates_or_resends_removed_suffix(self) -> None:
        await self.seed(earlier=True)
        suffix_ids = {block.message.id for block in self.blocks[1:]}
        await self.edit()
        self.assertEqual(
            [(kind, message_id) for kind, message_id, _ in self.emitter.events
             if message_id in suffix_ids and kind in {"update", "send"}], [],
        )

    async def test_edit_uses_captured_text_and_preserves_message_and_element_ids(self) -> None:
        await self.seed()
        source_id, image_id = self.source.id, self.image.id
        await self.edit("  edited  ")
        self.assert_edited()
        self.assertEqual(self.source.id, source_id)
        self.assertIs(self.source.elements[0], self.image)
        self.assertEqual(self.image.id, image_id)
        self.assertEqual(self.image.chainlit_key, "original-file")
        self.assertEqual(self.session.conversation.messages()[0].attachments, [self.attachment])
        image_content = self.request_content(self.requests[-1][-1])[1]
        assert isinstance(image_content, BinaryContent)
        self.assertEqual(image_content.data, self.attachment.data)
        self.assertEqual(self.emitter.elements[-1]["id"], image_id)
        self.assertEqual(self.emitter.elements[-1]["forId"], source_id)
        self.assertFalse(any(kind == "send" and message_id == source_id
                             for kind, message_id, _ in self.emitter.events))

    async def test_repeated_edits_keep_the_latest_visible_request(self) -> None:
        await self.seed()
        await self.edit("first edit")
        await self.edit("second edit")
        self.assert_edited("second edit")
        self.assertEqual(len(self.blocks), 2)

    async def test_regenerate_continue_and_reconnect_use_the_edited_branch(self) -> None:
        modes: tuple[Literal["regenerate", "continue", "reconnect"], ...] = (
            "regenerate", "continue", "reconnect",
        )
        for mode in modes:
            with self.subTest(mode=mode):
                await self.seed(earlier=True)
                await self.edit()
                match mode:
                    case "reconnect":
                        await generation.reconcile_blocks(self.session)
                        self.assertIsNone(self.jobs.terminal(self.ws.id))
                        await generation.reconcile_blocks(self.session)
                    case "regenerate" | "continue":
                        await generation.run(
                            GenerationIntent(mode, "continue" if mode == "continue" else ""),
                            action_message_id=self.blocks[-1].message.id,
                        )
                        self.assertEqual(self.request_content(self.requests[-1][0])[0], "edited")
                    case unreachable:
                        assert_never(unreachable)
                self.assert_edited()
                self.assertEqual(len(self.blocks), 2)

    async def test_failed_edit_keeps_edited_user_only_attempt(self) -> None:
        await self.seed(failed=True)
        self.provider_fails = True
        await self.edit()
        self.assert_edited()
        self.assertEqual(len(self.session.conversation.raw_history), 1)
        self.assertEqual(len(self.blocks), 1)

    async def test_cancel_during_edit_update_keeps_request_without_starting_provider(self) -> None:
        await self.seed()
        self.source.content = "edited"
        await self.source.update()
        original_update = self.emitter.update_step

        async def cancel_on_update(step_dict: StepDict) -> None:
            await original_update(step_dict)
            if step_dict["id"] == self.source.id:
                self.jobs.cancel(self.session)

        with patch.object(self.emitter, "update_step", cancel_on_update):
            await generation.run(GenerationIntent("send", "edited", (self.attachment,)), self.source)
        self.assert_edited()
        self.assertEqual(self.requests, [])
        self.assertEqual(len(self.blocks), 1)
        self.assertEqual(self.jobs.terminal(self.ws.id), GenerationResult("cancelled"))

    async def test_active_generation_rejects_edit_without_a_second_provider_job(self) -> None:
        await self.seed(failed=True)
        self.release = anyio.Event()
        async with anyio.create_task_group() as task_group:
            task_group.start_soon(generation.run, GenerationIntent("regenerate"))
            with anyio.fail_after(2):
                await self.started.wait()
            job = self.jobs.get(self.session)
            history = self.session.conversation.raw_history
            await self.edit("rejected edit")
            self.assertIs(self.jobs.get(self.session), job)
            self.assertEqual(len(self.requests), 1)
            self.assertEqual(self.session.conversation.raw_history, history)
            self.release.set()
