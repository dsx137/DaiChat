from __future__ import annotations

import unittest
from collections.abc import AsyncIterator
from contextlib import redirect_stderr
from gc import collect
from io import StringIO
from typing import TypeAlias
from unittest.mock import AsyncMock, patch
from weakref import ref

import anyio
from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import UsageLimits

from src.core.chat import Attachment, ChatSession, ProviderError, StreamEvent
from src.core.commands import GenerationIntent
from src.core.turns import Conversation, TurnId
from src.infrastructure.runtime import StageAgents, TurnRuntime
from src.ui import chat as ui
from src.ui import generation
from src.ui.generation_jobs import (
    GenerationJob,
    GenerationJobs,
    GenerationRequest,
    GenerationResult,
)


class FakeMessage:
    def __init__(self, message_id: str = "", **kwargs: str) -> None:
        self.id = message_id or "generated"
        self.content = kwargs.get("content", "")
        self.type = kwargs.get("type", "")
        self.actions = []
        self.remove = AsyncMock()
        self.send = AsyncMock(side_effect=lambda: sent_messages.append(self))


class FakeUserSession:
    def __init__(self, values: dict[str, SessionValue]) -> None:
        self.values = values

    def get(self, key: str, default: SessionValue = None) -> SessionValue:
        return self.values.get(key, default)

    def set(self, key: str, value: SessionValue) -> None:
        self.values[key] = value


sent_messages: list[FakeMessage] = []
SessionValue: TypeAlias = (
    ChatSession | list[ui.MessageBlock] | bool | GenerationResult | str | None
)


class UnexpectedProducerError(Exception):
    pass


class GenerationContractTests(unittest.TestCase):
    def test_terminal_job_releases_session_reference_and_registry_entry(self) -> None:
        session = ChatSession("Tester", streaming=False)
        session_ref = ref(session)
        jobs = GenerationJobs()

        async def exercise() -> None:
            job = jobs.start(
                session, GenerationRequest("prompt", (), False), "terminal-session"
            )
            assert job is not None
            result = await job.wait()
            self.assertEqual(result.status, "failed")
            self.assertIsNone(jobs.get(session))
            terminal = jobs.take_terminal("terminal-session")
            self.assertIsNotNone(terminal)

        anyio.run(exercise)
        del session
        collect()
        self.assertIsNone(session_ref())

    def test_cancelled_generation_is_not_rendered_as_success(self) -> None:
        started = anyio.Event()

        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                started.set()
                yield StreamEvent.text("partial")
                await anyio.sleep_forever()

        async def render(events: AsyncIterator[StreamEvent], block: ui.MessageBlock) -> None:
            async for event in events:
                if event.kind == "text":
                    block.sent = True

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            reply = ui.MessageBlock(FakeMessage("reply"), sent=False)
            values: dict[str, ChatSession | list[ui.MessageBlock] | bool | None] = {
                "session": session,
                "message_blocks": [],
            }
            user_session = FakeUserSession(values)
            generation_run = generation.GenerationRun(reply, "prompt", [], False)
            with (
                patch.object(generation, "generation_jobs", GenerationJobs()) as jobs,
                patch.object(generation.cl, "user_session", user_session),
                patch.object(generation, "_prepare", AsyncMock(return_value=generation_run)),
                patch.object(ui, "render_events", render),
                patch.object(ui, "set_reply_actions", AsyncMock()) as set_actions,
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                async with anyio.create_task_group() as task_group:
                    task_group.start_soon(
                        generation.run,
                        GenerationIntent("send", "prompt"),
                        FakeMessage("source"),
                    )
                    await started.wait()
                    job = jobs.get(session)
                    assert job is not None
                    job.cancel()

            set_actions.assert_not_awaited()
            toast.assert_not_awaited()

        anyio.run(exercise)

    def test_unexpected_producer_error_finishes_as_terminal_failure(self) -> None:
        class Provider:
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                raise UnexpectedProducerError("unexpected producer failure")
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            job = GenerationJob(Provider(), GenerationRequest("prompt", (), False))
            job.start()
            with anyio.fail_after(1):
                result = await job.wait()
            self.assertEqual(result.status, "failed")
            self.assertIsInstance(result.error, ProviderError)
            self.assertEqual(str(result.error), "unexpected producer failure")

        anyio.run(exercise)

    def test_terminal_result_reconciles_after_subscribers_close(self) -> None:
        released = anyio.Event()

        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                yield StreamEvent.text("reply")
                await released.wait()

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            jobs = GenerationJobs()
            job = jobs.start(
                session, GenerationRequest("prompt", (), False), "second-session"
            )
            assert job is not None
            first = job.subscribe()
            second = job.subscribe()
            self.assertEqual((await anext(first)).content, "reply")
            self.assertEqual((await anext(second)).content, "reply")
            released.set()
            result = await job.wait()
            self.assertEqual(result.status, "succeeded")
            await first.aclose()
            await second.aclose()
            values: dict[str, ChatSession | bool | GenerationResult | str | None] = {
                "session": session,
                "generation_active": True,
                "session_id": "second-session",
            }
            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
            ):
                reconciled = generation.reconcile(session)
            self.assertIsNotNone(reconciled)
            assert reconciled is not None
            self.assertEqual(reconciled.status, "succeeded")
            self.assertFalse(values["generation_active"])
            self.assertIsNone(jobs.get(session))
            self.assertIsNone(jobs.take_terminal("second-session"))

        anyio.run(exercise)

    def test_live_callback_reconciles_retained_job_state(self) -> None:
        released = anyio.Event()

        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                yield StreamEvent.text("reply")
                await released.wait()

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            jobs = GenerationJobs()
            job = jobs.start(
                session, GenerationRequest("prompt", (), False), "live-session"
            )
            assert job is not None
            subscriber = job.subscribe()
            self.assertEqual((await anext(subscriber)).content, "reply")
            values: dict[str, ChatSession | bool | GenerationResult | str | None] = {
                "session": session,
                "generation_active": False,
                "session_id": "live-session",
            }
            user_session = FakeUserSession(values)
            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", user_session),
            ):
                self.assertIsNone(generation.reconcile(session))
                self.assertTrue(values["generation_active"])
                released.set()
                await job.wait()
                await subscriber.aclose()
                result = generation.reconcile(session)

            assert result is not None
            self.assertEqual(result.status, "succeeded")
            self.assertFalse(values["generation_active"])
            self.assertIsNone(jobs.take_terminal("live-session"))

        anyio.run(exercise)

    def test_emitter_loss_does_not_cancel_provider_job(self) -> None:
        released = anyio.Event()
        provider_finished = anyio.Event()

        class Provider:
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                yield StreamEvent.step_start("provider")
                await released.wait()
                yield StreamEvent.text("reply")
                provider_finished.set()

        async def exercise() -> None:
            request = GenerationRequest("prompt", (), False)
            job = GenerationJob(Provider(), request)
            job.start()
            subscriber = job.subscribe()
            self.assertEqual((await anext(subscriber)).kind, "step_start")
            await subscriber.aclose()
            released.set()
            result = await job.wait()
            self.assertEqual(result.status, "succeeded")
            self.assertTrue(provider_finished.is_set())

        anyio.run(exercise)

    def test_explicit_job_stop_cancels_provider_work(self) -> None:
        started = anyio.Event()
        cancelled = anyio.Event()

        class Provider:
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                started.set()
                try:
                    await anyio.sleep_forever()
                except anyio.get_cancelled_exc_class():
                    cancelled.set()
                    raise
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            request = GenerationRequest("prompt", (), False)
            job = GenerationJob(Provider(), request)
            job.start()
            await started.wait()
            job.cancel()
            result = await job.wait()
            self.assertEqual(result.status, "cancelled")
            self.assertTrue(cancelled.is_set())

        anyio.run(exercise)

    def test_cancelling_scope_backed_stream_finishes_as_cancelled(self) -> None:
        entered = anyio.Event()
        closed = anyio.Event()

        class Provider:
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                with anyio.CancelScope():
                    entered.set()
                    try:
                        yield StreamEvent.text("reply")
                        await anyio.sleep_forever()
                    finally:
                        closed.set()

        async def exercise() -> None:
            job = GenerationJob(Provider(), GenerationRequest("prompt", (), False))
            job.start()
            await entered.wait()
            job.cancel()
            result = await job.wait()
            self.assertIsNone(result.error)
            self.assertEqual(result.status, "cancelled")
            self.assertTrue(closed.is_set())

        anyio.run(exercise)

    def test_cancelling_pydantic_graph_run_finishes_without_finalizer_error(self) -> None:
        entered = anyio.Event()
        finalized = anyio.Event()
        stderr = StringIO()

        async def stream_function(*_args: object) -> AsyncIterator[str]:
            with anyio.CancelScope():
                entered.set()
                try:
                    yield "first"
                    await anyio.sleep_forever()
                finally:
                    finalized.set()

        async def exercise() -> tuple[GenerationResult, GenerationJob]:
            runtime = TurnRuntime(
                stage_agents=StageAgents(
                    assembler=None,
                    chatter=Agent(FunctionModel(stream_function=stream_function)),
                    scriber=None,
                    compactor=None,
                    assembler_limits=UsageLimits(),
                    chatter_limits=UsageLimits(),
                    scriber_limits=UsageLimits(),
                    compactor_limits=UsageLimits(),
                ),
                backend_agents_enabled=False,
            )
            session = ChatSession("Tester", streaming=True, runtime=runtime)
            job = GenerationJob(session, GenerationRequest("prompt", (), False))
            job.start()
            await entered.wait()
            job.cancel()
            with anyio.fail_after(1):
                result = await job.wait()
            self.assertTrue(finalized.is_set())
            await session.aclose()
            return result, job

        with redirect_stderr(stderr):
            result, job = anyio.run(
                exercise, backend="asyncio", backend_options={"debug": True}
            )
            collect()

        self.assertEqual(result.status, "cancelled")
        self.assertIsNone(result.error)
        self.assertIsNone(job._task)
        self.assertNotIn("Attempted to exit a cancel scope", stderr.getvalue())
        self.assertNotIn("Task exception was never retrieved", stderr.getvalue())

    def test_generation_jobs_reject_a_second_active_job(self) -> None:
        session = ChatSession("Tester", streaming=False)
        request = GenerationRequest("prompt", (), False)
        jobs = GenerationJobs()

        async def exercise() -> None:
            first = jobs.start(session, request)
            assert first is not None
            self.assertIsNone(jobs.start(session, request))
            self.assertIs(jobs.get(session), first)
            result = await first.wait()
            self.assertEqual(result.status, "failed")
            self.assertFalse(jobs.active(session))

        anyio.run(exercise)

    def test_provider_failure_is_retained_on_the_job(self) -> None:
        class Provider:
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                raise ProviderError("provider unavailable")
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            job = GenerationJob(
                Provider(), GenerationRequest("prompt", (), False)
            )
            job.start()
            with self.assertRaisesRegex(ProviderError, "provider unavailable"):
                async for _ in job.subscribe():
                    pass
            result = await job.wait()
            self.assertEqual(result.status, "failed")
            self.assertEqual(str(result.error), "provider unavailable")

        anyio.run(exercise)

    def test_session_cancel_reaches_job_before_events_assigns_session_task(self) -> None:
        started = anyio.Event()
        cancelled = anyio.Event()

        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                started.set()
                try:
                    await anyio.sleep_forever()
                except anyio.get_cancelled_exc_class():
                    cancelled.set()
                    raise
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            jobs = GenerationJobs()
            job = jobs.start(session, GenerationRequest("prompt", (), False))
            assert job is not None
            session.cancel()
            with anyio.fail_after(1):
                result = await job.wait()
            self.assertEqual(result.status, "cancelled")
            self.assertTrue(cancelled.is_set() or not started.is_set())

        anyio.run(exercise)

    def test_active_reservation_lasts_until_subscriber_closes(self) -> None:
        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                yield StreamEvent.text("reply")

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            jobs = GenerationJobs()
            job = jobs.start(session, GenerationRequest("prompt", (), False))
            assert job is not None
            subscriber = job.subscribe()
            self.assertEqual((await anext(subscriber)).content, "reply")
            await job.wait()
            self.assertTrue(jobs.active(session))
            await subscriber.aclose()
            self.assertFalse(jobs.active(session))

        anyio.run(exercise)

    def test_new_conversation_has_no_generated_turns(self) -> None:
        self.assertEqual(Conversation().raw_history, ())

    def test_provider_failure_keeps_user_block_and_removes_reply(self) -> None:
        user_message = FakeMessage("user")
        reply_message = FakeMessage("reply")
        user_block = ui.MessageBlock(user_message)
        reply_block = ui.MessageBlock(reply_message, sent=False)
        values = {
            "session": ChatSession("Tester", True),
            "message_blocks": [user_block, reply_block],
        }
        user_session = FakeUserSession(values)
        generation_run = generation.GenerationRun(reply_block, "prompt", [], False)

        async def exercise() -> None:
            with (
                patch.object(generation.cl, "user_session", user_session),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(generation, "_prepare", AsyncMock(return_value=generation_run)),
                patch.object(
                    ui,
                    "render_events",
                    AsyncMock(side_effect=ProviderError("provider unavailable")),
                ),
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                await generation.run(GenerationIntent("send", "prompt"), user_message)
                toast.assert_awaited_once_with(
                    "模型请求失败：provider unavailable", "error"
                )

        anyio.run(exercise)
        self.assertEqual(values["message_blocks"], [user_block])
        reply_message.remove.assert_awaited_once()
        self.assertEqual(len(sent_messages), 1)
        self.assertEqual(sent_messages[0].type, "system_message")
        self.assertEqual(sent_messages[0].content, "模型请求失败：provider unavailable")
        sent_messages.clear()

    def test_empty_generation_keeps_user_block_and_shows_warning(self) -> None:
        user_message = FakeMessage("user")
        reply_message = FakeMessage("reply")
        user_block = ui.MessageBlock(user_message)
        reply_block = ui.MessageBlock(reply_message, sent=False)
        values = {
            "session": ChatSession("Tester", True),
            "message_blocks": [user_block, reply_block],
        }
        user_session = FakeUserSession(values)
        generation_run = generation.GenerationRun(reply_block, "prompt", [], False)

        async def exercise() -> None:
            with (
                patch.object(generation.cl, "user_session", user_session),
                patch.object(generation, "_prepare", AsyncMock(return_value=generation_run)),
                patch.object(ui, "render_events", AsyncMock()),
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                await generation.run(GenerationIntent("send", "prompt"), user_message)
                toast.assert_awaited_once_with(
                    "模型请求失败：Empty response from chat", "error"
                )

        anyio.run(exercise)
        self.assertEqual(values["message_blocks"], [user_block])
        reply_message.remove.assert_awaited_once()
