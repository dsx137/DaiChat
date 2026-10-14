from __future__ import annotations

import runpy
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import anyio
import chainlit as cl
import chainlit.socket as socket
from chainlit.chat_context import chat_context
from chainlit.config import config
from chainlit.context import ChainlitContext, context_var, get_context, local_steps
from chainlit.session import WebsocketSession, ws_sessions_id, ws_sessions_sid
from chainlit.user_session import user_sessions
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits

from src.core.chat import ChatSession
from src.core.commands import GenerationIntent
from src.infrastructure.runtime import StageAgents, TurnRuntime
from src.ui import chat as ui
from src.ui import handlers


class MessageRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.emit = AsyncMock()
        self.ws = WebsocketSession(
            id=self.id(), socket_id=self.id(), emit=self.emit,
            emit_call=AsyncMock(), user_env={}, client_type="webapp",
        )
        self.ws.has_first_interaction = True
        self.context_token = context_var.set(ChainlitContext(self.ws))
        self.steps_token = local_steps.set([])
        self.requests: list[list[ModelMessage]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            self.requests.append(messages)
            return ModelResponse(parts=[TextPart("reply")])

        self.session = ChatSession(
            "Tester", False,
            runtime=TurnRuntime(stage_agents=StageAgents(
                chatter=Agent(FunctionModel(respond)), chatter_limits=UsageLimits(),
            )),
        )
        cl.user_session.set("session", self.session)
        cl.user_session.set("session_id", self.ws.id)
        cl.user_session.set("message_blocks", [])
        self.enterContext(patch.object(config, "code", config.code.model_copy(deep=True)))

    async def asyncTearDown(self) -> None:
        await self.session.aclose()
        chat_context.clear()
        user_sessions.pop(self.ws.id, None)
        ws_sessions_sid.pop(self.ws.socket_id, None)
        ws_sessions_id.pop(self.ws.id, None)
        local_steps.reset(self.steps_token)
        context_var.reset(self.context_token)

    async def seed(self) -> tuple[cl.Message, cl.Message]:
        source = cl.Message(content="original", type="user_message")
        reply = cl.Message(content="old reply")
        turn_id = self.session.conversation.append_user(source.content)
        self.session.conversation.append_assistant(turn_id, reply.content)
        for message in (source, reply):
            chat_context.add(message)
        cl.user_session.set("message_blocks", [ui.MessageBlock(source), ui.MessageBlock(reply)])
        return source, reply

    async def assert_rejected(self, message_id: str) -> None:
        history = self.session.conversation.raw_history
        messages = [(message.id, message.content) for message in chat_context.get()]
        blocks = list(cl.user_session.get("message_blocks"))
        self.emit.reset_mock()

        with self.assertLogs("chainlit", level="WARNING") as logs:
            await socket.edit_message(
                self.ws.socket_id, {"message": {"id": message_id, "output": "stale edit"}},
            )

        self.assertEqual([call.args[0] for call in self.emit.await_args_list],
                         ["task_start", "toast", "task_end"])
        toast = self.emit.await_args_list[1].args[1]
        self.assertEqual(toast["type"], "error")
        self.assertIn("消息已失效", toast["message"])
        self.assertIn("重新发送", toast["message"])
        self.assertTrue(any("missing" in record.getMessage().lower() for record in logs.records))
        self.assertFalse(any(record.exc_info for record in logs.records))
        self.assertEqual(self.requests, [])
        self.assertEqual(self.session.conversation.raw_history, history)
        self.assertEqual([(message.id, message.content) for message in chat_context.get()], messages)
        self.assertEqual(cl.user_session.get("message_blocks"), blocks)

    async def test_missing_edit_id_is_rejected_without_generation_or_history_changes(self) -> None:
        await self.seed()
        await self.assert_rejected("unknown-message")

    async def test_truncated_suffix_id_is_rejected_without_generation_or_history_changes(self) -> None:
        source, _ = await self.seed()
        suffix = cl.Message(content="suffix", type="user_message")
        chat_context.add(suffix)
        with patch.object(handlers.generation, "run", AsyncMock()):
            await socket.edit_message(
                self.ws.socket_id, {"message": {"id": source.id, "output": "edited"}},
            )
        self.assertNotIn(suffix, chat_context.get())
        await self.assert_rejected(suffix.id)

    async def test_new_message_keeps_chainlit_parent_tracing(self) -> None:
        source = cl.Message(content="new prompt", type="user_message")
        parents: list[str] = []

        async def generate(intent: GenerationIntent, message: cl.Message) -> None:
            self.assertEqual(intent.prompt, "new prompt")
            self.assertIsNotNone(get_context().current_run)
            parents.append(get_context().current_run.parent_id)
            self.assertIs(message, chat_context.get()[-1])

        with patch.object(handlers.generation, "run", AsyncMock(side_effect=generate)) as run:
            await socket.process_message(self.ws, {"message": source.to_dict()})

        self.assertEqual(parents, [source.id])
        run.assert_awaited_once()
        self.assertEqual(self.emit.await_args_list[-1].args[0], "task_end")
        self.assertEqual(len([call for call in self.emit.await_args_list
                              if call.args[0] == "new_message" and call.args[1]["type"] == "run"]), 1)

    async def test_valid_edit_keeps_message_identity_and_parent_tracing(self) -> None:
        source, reply = await self.seed()
        parents: list[str] = []

        async def generate(intent: GenerationIntent, message: cl.Message) -> None:
            self.assertIs(message, source)
            self.assertEqual(intent.prompt, "edited")
            parents.append(get_context().current_run.parent_id)

        with patch.object(handlers.generation, "run", AsyncMock(side_effect=generate)) as run:
            await socket.edit_message(
                self.ws.socket_id, {"message": {"id": source.id, "output": "edited"}},
            )

        self.assertEqual(parents, [source.id])
        self.assertEqual(source.content, "edited")
        self.assertNotIn(reply, chat_context.get())
        run.assert_awaited_once()
        self.assertEqual(self.emit.await_args_list[-1].args[0], "task_end")

    async def test_registration_replaces_previous_guard_and_preserves_other_hooks(self) -> None:
        previous = AsyncMock()
        config.code.on_message = previous
        other_hooks = {key: value for key, value in vars(config.code).items() if key != "on_message"}
        callback = AsyncMock()
        handlers._on_message_with_guard(callback)
        handlers._on_message_with_guard(callback)
        source = cl.Message(content="prompt", type="user_message")

        await config.code.on_message(source)

        callback.assert_awaited_once_with(source)
        previous.assert_not_awaited()
        self.assertEqual({key: value for key, value in vars(config.code).items()
                          if key != "on_message"}, other_hooks)
        self.assertEqual(len([call for call in self.emit.await_args_list
                              if call.args[0] == "new_message"]), 1)

    async def test_module_reexecution_registers_fresh_callbacks(self) -> None:
        path = str(Path(handlers.__file__))
        runpy.run_path(path)
        first = config.code.on_message
        runpy.run_path(path)
        second = config.code.on_message
        source = cl.Message(content="prompt", type="user_message")

        with patch.object(handlers.generation, "run", AsyncMock()) as run:
            await second(source)

        self.assertIsNot(first, second)
        run.assert_awaited_once()
        self.assertEqual(len([call for call in self.emit.await_args_list
                              if call.args[0] == "new_message"]), 1)

    async def test_valid_callback_keeps_chainlit_error_and_cancellation_handling(self) -> None:
        for error in (RuntimeError("callback failed"), anyio.get_cancelled_exc_class()()):
            with self.subTest(error=type(error).__name__):
                source, _ = await self.seed()
                self.emit.reset_mock()
                with (
                    patch.object(handlers.generation, "run", AsyncMock(side_effect=error)),
                    patch("chainlit.utils.logger.exception") as log,
                ):
                    await socket.edit_message(
                        self.ws.socket_id, {"message": {"id": source.id, "output": "edited"}},
                    )
                self.assertEqual(self.emit.await_args_list[-1].args[0], "task_end")
                self.assertEqual(log.call_count, int(isinstance(error, RuntimeError)))
