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

from src.core.chat import Attachment, ChatSession, INTERRUPTED, ProviderError, StreamEvent
from src.core.commands import GenerationIntent
from src.core.turns import AssistantTurn, Conversation, TurnId, UserTurn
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
        self.elements = []
        self.remove = AsyncMock()
        self.update = AsyncMock()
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
    def test_request_staging_waits_for_lifecycle_mutation(self) -> None:
        session = ChatSession("Tester", streaming=False)
        staged = anyio.Event()

        async def drive() -> None:
            async def stage() -> None:
                await session.stage_user_request("hello", [])
                staged.set()

            async with anyio.create_task_group() as task_group:
                async with session._lifecycle_lock:
                    task_group.start_soon(stage)
                    await anyio.sleep(0)
                    self.assertEqual(session.conversation.raw_history, ())
                    self.assertFalse(staged.is_set())
                await staged.wait()

        anyio.run(drive)
        self.assertEqual(session.conversation.messages()[0].content, "hello")

    def test_staged_request_cancel_after_text_keeps_interrupted_reply(self) -> None:
        started = anyio.Event()

        async def stream_function(*_args: object) -> AsyncIterator[str]:
            yield "partial"
            started.set()
            await anyio.sleep_forever()

        session = ChatSession(
            "Tester",
            streaming=True,
            runtime=TurnRuntime(
                stage_agents=StageAgents(
                    chatter=Agent(FunctionModel(stream_function=stream_function)),
                    chatter_limits=UsageLimits(),
                )
            ),
        )
        turn_id = anyio.run(lambda: session.stage_user_request("hello", []))

        async def drive() -> None:
            async def consume() -> None:
                await _collect_events(session, staged_turn_id=turn_id)

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(consume)
                await started.wait()
                session.cancel()

        anyio.run(drive)
        self.assertEqual(
            session.conversation.raw_history,
            (
                UserTurn(turn_id, "hello"),
                AssistantTurn(turn_id, f"partial{INTERRUPTED}"),
            ),
        )

    def test_staged_request_failure_after_text_discards_partial_reply(self) -> None:
        async def stream_function(*_args: object) -> AsyncIterator[str]:
            yield "partial"
            raise ProviderError("provider failed")

        session = ChatSession(
            "Tester",
            streaming=True,
            runtime=TurnRuntime(
                stage_agents=StageAgents(
                    chatter=Agent(FunctionModel(stream_function=stream_function)),
                    chatter_limits=UsageLimits(),
                )
            ),
        )
        turn_id = anyio.run(lambda: session.stage_user_request("hello", []))

        with self.assertRaises(ProviderError):
            anyio.run(lambda: _collect_events(session, staged_turn_id=turn_id))

        self.assertEqual(
            session.conversation.raw_history,
            (UserTurn(turn_id, "hello"),),
        )

    def test_continuation_cancel_after_text_keeps_interrupted_extension(self) -> None:
        started = anyio.Event()

        async def stream_function(*_args: object) -> AsyncIterator[str]:
            yield " continuation"
            started.set()
            await anyio.sleep_forever()

        session = ChatSession(
            "Tester",
            streaming=True,
            runtime=TurnRuntime(
                stage_agents=StageAgents(
                    chatter=Agent(FunctionModel(stream_function=stream_function)),
                    chatter_limits=UsageLimits(),
                )
            ),
        )
        turn_id = session.conversation.append_user("hello")
        session.conversation.append_assistant(turn_id, "reply")

        async def drive() -> None:
            async def consume() -> None:
                await _collect_events(
                    session, continuing=True, continuation_turn_id=turn_id
                )

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(consume)
                await started.wait()
                session.cancel()

        anyio.run(drive)
        self.assertEqual(
            session.conversation.raw_history,
            (
                UserTurn(turn_id, "hello"),
                AssistantTurn(turn_id, f"reply continuation{INTERRUPTED}"),
            ),
        )

    def test_stream_can_be_closed_by_a_different_task(self) -> None:
        yielded = anyio.Event()
        closed = anyio.Event()

        async def stream_function(*_args: object) -> AsyncIterator[str]:
            yield "reply"
            await closed.wait()

        session = ChatSession(
            "Tester",
            streaming=True,
            runtime=TurnRuntime(
                stage_agents=StageAgents(
                    chatter=Agent(FunctionModel(stream_function=stream_function)),
                    chatter_limits=UsageLimits(),
                )
            ),
        )

        async def drive() -> None:
            stream = session._events("hello", [])

            async def advance() -> None:
                event = await anext(stream)
                self.assertEqual(event.kind, "text")
                yielded.set()
                await closed.wait()

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(advance)
                await yielded.wait()
                await stream.aclose()
                closed.set()

        anyio.run(drive)

    def test_cancelled_reservation_never_starts_provider(self) -> None:
        entered = False

        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                nonlocal entered
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                entered = True
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            jobs = GenerationJobs()
            self.assertTrue(jobs.reserve(session))
            jobs.cancel(session)
            job = jobs.start(session, GenerationRequest("prompt", (), False))
            assert job is not None

            result = await job.wait()

            self.assertEqual(result.status, "cancelled")
            self.assertFalse(entered)

        anyio.run(exercise)

    def test_older_continuation_preparation_keeps_suffix_until_commit(self) -> None:
        async def exercise() -> None:
            session = ChatSession("Tester", streaming=False)
            first = session.conversation.append_user("first")
            session.conversation.append_assistant(first, "first reply")
            second = session.conversation.append_user("second")
            session.conversation.append_assistant(second, "second reply")
            blocks = [
                ui.MessageBlock(FakeMessage("first-user")),
                ui.MessageBlock(FakeMessage("first-reply")),
                ui.MessageBlock(FakeMessage("second-user")),
                ui.MessageBlock(FakeMessage("second-reply")),
            ]

            prepared = await generation._prepare(
                GenerationIntent("continue", "continue"),
                session,
                blocks,
                None,
                "first-reply",
            )

            assert prepared is not None
            self.assertEqual(prepared.continuation_turn_id, first)
            self.assertEqual(len(blocks), 4)

        anyio.run(exercise)

    def test_cancelled_run_removes_transient_steps_without_assistant(self) -> None:
        class TransientStep:
            def __init__(self) -> None:
                self.remove = AsyncMock()

        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
                staged_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del (
                    prompt,
                    attachments,
                    continuing,
                    replacement_turn_id,
                    continuation_turn_id,
                    staged_turn_id,
                )
                await anyio.sleep_forever()
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            source = FakeMessage("source", content="hello")
            values: dict[str, SessionValue] = {
                "session": session,
                "message_blocks": [],
            }
            jobs = GenerationJobs()
            step = TransientStep()

            async def render(
                events: AsyncIterator[StreamEvent], block: ui.MessageBlock
            ) -> None:
                block.steps.append(step)
                job = jobs.get(session)
                assert job is not None
                job.cancel()
                async for _ in events:
                    pass

            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(ui, "render_events", render),
                patch.object(ui, "toast", AsyncMock()),
            ):
                await generation.run(GenerationIntent("send", "hello"), source)

            step.remove.assert_awaited_once_with()

        anyio.run(exercise)

    def test_cancelled_continuation_without_text_removes_transient_steps(self) -> None:
        class TransientStep:
            def __init__(self) -> None:
                self.remove = AsyncMock()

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
                await anyio.sleep_forever()
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            turn_id = session.conversation.append_user("hello")
            session.conversation.append_assistant(turn_id, "reply")
            user_block = ui.MessageBlock(FakeMessage("user", content="hello"))
            reply_block = ui.MessageBlock(FakeMessage("reply", content="reply"))
            values: dict[str, SessionValue] = {
                "session": session,
                "message_blocks": [user_block, reply_block],
            }
            jobs = GenerationJobs()
            step = TransientStep()
            prepared = generation.GenerationRun(
                reply_block,
                "continue",
                [],
                True,
                continuation_turn_id=turn_id,
                original_reply_content="reply",
            )

            async def render(
                events: AsyncIterator[StreamEvent], block: ui.MessageBlock
            ) -> None:
                block.steps.append(step)
                job = jobs.get(session)
                assert job is not None
                job.cancel()
                async for _ in events:
                    pass

            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(
                    generation, "_prepare", AsyncMock(return_value=prepared)
                ),
                patch.object(ui, "render_events", render),
                patch.object(ui, "toast", AsyncMock()),
            ):
                await generation.run(GenerationIntent("continue", "continue"))

            step.remove.assert_awaited_once_with()
            self.assertEqual(reply_block.steps, [])

        anyio.run(exercise)

    def test_reconcile_materializes_missing_terminal_assistant(self) -> None:
        async def exercise() -> None:
            sent_messages.clear()
            session = ChatSession("Tester", streaming=False)
            turn_id = session.conversation.append_user("hello")
            session.conversation.append_assistant(turn_id, "partial")
            user_block = ui.MessageBlock(FakeMessage("user", content="hello"))
            values: dict[str, SessionValue] = {
                "session": session,
                "session_id": "reconnect",
                "message_blocks": [user_block],
            }
            jobs = GenerationJobs()
            jobs._terminal["reconnect"] = GenerationResult("cancelled")
            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(ui, "set_reply_actions", AsyncMock()) as set_actions,
            ):
                result = await generation.reconcile_blocks(session)

            self.assertEqual(result, GenerationResult("cancelled"))
            blocks = values["message_blocks"]
            assert isinstance(blocks, list)
            self.assertEqual(len(blocks), 2)
            self.assertEqual(blocks[-1].message.content, "partial")
            self.assertTrue(blocks[-1].sent)
            set_actions.assert_awaited_once_with(blocks[-1])

        anyio.run(exercise)

    def test_reconcile_updates_continuation_and_removes_stale_suffix(self) -> None:
        async def exercise() -> None:
            session = ChatSession("Tester", streaming=False)
            turn_id = session.conversation.append_user("first")
            session.conversation.append_assistant(turn_id, "first reply continued")
            first_user = ui.MessageBlock(FakeMessage("first-user", content="first"))
            first_reply = ui.MessageBlock(
                FakeMessage("first-reply", content="first reply")
            )
            stale_user = ui.MessageBlock(FakeMessage("stale-user", content="second"))
            stale_reply = ui.MessageBlock(
                FakeMessage("stale-reply", content="second reply")
            )
            values: dict[str, SessionValue] = {
                "session": session,
                "session_id": "continuation-reconnect",
                "message_blocks": [
                    first_user,
                    first_reply,
                    stale_user,
                    stale_reply,
                ],
            }
            jobs = GenerationJobs()
            jobs._terminal["continuation-reconnect"] = GenerationResult("succeeded")
            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(ui, "set_reply_actions", AsyncMock()),
            ):
                result = await generation.reconcile_blocks(session)

            self.assertEqual(result, GenerationResult("succeeded"))
            self.assertEqual(values["message_blocks"], [first_user, first_reply])
            self.assertEqual(first_reply.message.content, "first reply continued")
            first_reply.message.update.assert_awaited_once_with()
            stale_user.message.remove.assert_awaited_once_with()
            stale_reply.message.remove.assert_awaited_once_with()
            self.assertIsNone(jobs.terminal("continuation-reconnect"))

        anyio.run(exercise)
    def test_edit_replaces_user_only_attempt_before_generation(self) -> None:
        async def exercise() -> None:
            session = ChatSession("Tester", streaming=False)
            original_turn_id = session.conversation.append_user("original")
            source = FakeMessage("user", content="edited")
            message_blocks = [ui.MessageBlock(source)]
            with patch.object(generation.cl, "Message", FakeMessage):
                prepared = await generation._prepare(
                    GenerationIntent("send", "edited"),
                    session,
                    message_blocks,
                    source,
                    None,
                )

            assert prepared is not None
            self.assertNotEqual(prepared.staged_turn_id, original_turn_id)
            self.assertEqual(
                session.conversation.raw_history,
                (UserTurn(prepared.staged_turn_id, "edited"),),
            )
            self.assertEqual(message_blocks, [ui.MessageBlock(source)])

        anyio.run(exercise)

    def test_regenerate_retries_latest_user_only_attempt(self) -> None:
        async def exercise() -> None:
            session = ChatSession("Tester", streaming=False)
            first = session.conversation.append_user("first")
            session.conversation.append_assistant(first, "reply")
            failed = session.conversation.append_user("failed prompt")
            message_blocks = [
                ui.MessageBlock(FakeMessage("first-user")),
                ui.MessageBlock(FakeMessage("first-reply")),
                ui.MessageBlock(FakeMessage("failed-user")),
            ]
            with patch.object(generation.cl, "Message", FakeMessage):
                prepared = await generation._prepare(
                    GenerationIntent("regenerate"),
                    session,
                    message_blocks,
                    None,
                    None,
                )

            assert prepared is not None
            self.assertNotEqual(prepared.staged_turn_id, failed)
            self.assertEqual(prepared.prompt, "failed prompt")
            self.assertEqual(
                session.conversation.raw_history[-1],
                UserTurn(prepared.staged_turn_id, "failed prompt"),
            )
            self.assertEqual(len(message_blocks), 3)

        anyio.run(exercise)

    def test_continue_rejects_user_only_tail_without_mutating_blocks(self) -> None:
        async def exercise() -> None:
            session = ChatSession("Tester", streaming=False)
            session.conversation.append_user("failed prompt")
            message_blocks = [ui.MessageBlock(FakeMessage("failed-user"))]
            with patch.object(ui, "toast", AsyncMock()) as toast:
                prepared = await generation._prepare(
                    GenerationIntent("continue", "continue"),
                    session,
                    message_blocks,
                    None,
                    None,
                )

            self.assertIsNone(prepared)
            self.assertEqual(len(message_blocks), 1)
            toast.assert_awaited_once_with("找不到要继续生成的回复。", "error")

        anyio.run(exercise)

    def test_immediate_cancel_keeps_staged_user_before_provider_starts(self) -> None:
        entered = False

        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
                staged_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                nonlocal entered
                del (
                    prompt,
                    attachments,
                    continuing,
                    replacement_turn_id,
                    continuation_turn_id,
                    staged_turn_id,
                )
                entered = True
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            session = Session("Tester", streaming=False)
            source = FakeMessage("source", content="hello")
            values: dict[str, SessionValue] = {
                "session": session,
                "message_blocks": [],
            }
            jobs = GenerationJobs()

            async def cancel_before_read(
                events: AsyncIterator[StreamEvent], block: ui.MessageBlock
            ) -> None:
                del block
                job = jobs.get(session)
                assert job is not None
                job.cancel()
                async for _ in events:
                    pass

            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(ui, "render_events", cancel_before_read),
                patch.object(ui, "toast", AsyncMock()),
            ):
                await generation.run(GenerationIntent("send", "hello"), source)

            turn_id = session.conversation.raw_history[0].turn_id
            self.assertFalse(entered)
            self.assertEqual(
                session.conversation.raw_history,
                (UserTurn(turn_id, "hello"),),
            )
            self.assertEqual(values["message_blocks"], [ui.MessageBlock(source)])

        anyio.run(exercise)

    def test_continuation_failure_restores_existing_reply_block(self) -> None:
        user_message = FakeMessage("user", content="hello")
        reply_message = FakeMessage("reply", content="replypartial")
        user_block = ui.MessageBlock(user_message)
        reply_block = ui.MessageBlock(reply_message)
        session = ChatSession("Tester", streaming=False)
        turn_id = session.conversation.append_user("hello")
        session.conversation.append_assistant(turn_id, "reply")
        values: dict[str, SessionValue] = {
            "session": session,
            "message_blocks": [user_block, reply_block],
        }
        generation_run = generation.GenerationRun(
            reply_block,
            "continue",
            [],
            True,
            continuation_turn_id=turn_id,
        )

        async def exercise() -> None:
            with (
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(
                    generation, "_prepare", AsyncMock(return_value=generation_run)
                ),
                patch.object(
                    ui,
                    "render_events",
                    AsyncMock(side_effect=ProviderError("provider unavailable")),
                ),
                patch.object(ui, "toast", AsyncMock()),
            ):
                await generation.run(GenerationIntent("continue", "continue"))

        anyio.run(exercise)

        self.assertEqual(values["message_blocks"], [user_block, reply_block])
        self.assertEqual(reply_message.content, "reply")
        reply_message.update.assert_awaited_once_with()
        reply_message.remove.assert_not_awaited()

    def test_provider_failure_keeps_user_block_and_uses_toast_only(self) -> None:
        class Session(ChatSession):
            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
                staged_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del (
                    prompt,
                    attachments,
                    continuing,
                    replacement_turn_id,
                    continuation_turn_id,
                    staged_turn_id,
                )
                raise ProviderError("provider failed")
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            sent_messages.clear()
            session = Session("Tester", streaming=False)
            source = FakeMessage("source", content="hello")
            message_blocks: list[ui.MessageBlock] = []
            values: dict[str, SessionValue] = {
                "session": session,
                "message_blocks": message_blocks,
            }
            with (
                patch.object(generation, "generation_jobs", GenerationJobs()),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                await generation.run(GenerationIntent("send", "hello"), source)

            turn_id = session.conversation.raw_history[0].turn_id
            self.assertEqual(
                session.conversation.raw_history,
                (UserTurn(turn_id, "hello"),),
            )
            self.assertEqual(values["message_blocks"], [ui.MessageBlock(source)])
            self.assertEqual(sent_messages, [])
            toast.assert_awaited_once_with("模型请求失败：provider failed", "error")

        anyio.run(exercise)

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
                yield StreamEvent.text("provider started")
                await released.wait()
                yield StreamEvent.text("reply")
                provider_finished.set()

        async def exercise() -> None:
            request = GenerationRequest("prompt", (), False)
            job = GenerationJob(Provider(), request)
            job.start()
            subscriber = job.subscribe()
            self.assertEqual((await anext(subscriber)).content, "provider started")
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
                    chatter=Agent(FunctionModel(stream_function=stream_function)),
                    chatter_limits=UsageLimits(),
                ),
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
        session = ChatSession("Tester", True)
        staged_turn_id = anyio.run(lambda: session.stage_user_request("prompt", []))
        values = {
            "session": session,
            "message_blocks": [user_block, reply_block],
        }
        user_session = FakeUserSession(values)
        generation_run = generation.GenerationRun(
            reply_block, "prompt", [], False, staged_turn_id=staged_turn_id
        )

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
        self.assertEqual(sent_messages, [])
        sent_messages.clear()

    def test_empty_generation_keeps_user_block_and_shows_warning(self) -> None:
        user_message = FakeMessage("user")
        reply_message = FakeMessage("reply")
        user_block = ui.MessageBlock(user_message)
        reply_block = ui.MessageBlock(reply_message, sent=False)
        session = ChatSession("Tester", True)
        staged_turn_id = anyio.run(lambda: session.stage_user_request("prompt", []))
        values = {
            "session": session,
            "message_blocks": [user_block, reply_block],
        }
        user_session = FakeUserSession(values)
        generation_run = generation.GenerationRun(
            reply_block, "prompt", [], False, staged_turn_id=staged_turn_id
        )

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


async def _collect_events(
    session: ChatSession,
    *,
    continuing: bool = False,
    continuation_turn_id: TurnId | None = None,
    staged_turn_id: TurnId | None = None,
) -> list[StreamEvent]:
    return [
        event
        async for event in session.events(
            "hello",
            [],
            continuing=continuing,
            continuation_turn_id=continuation_turn_id,
            staged_turn_id=staged_turn_id,
        )
    ]
