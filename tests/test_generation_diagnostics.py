from __future__ import annotations

import logging
import unittest
from collections.abc import AsyncIterator
from contextlib import ExitStack
from io import StringIO
from unittest.mock import AsyncMock, patch

import anyio
import httpcore
import httpx
from chainlit.logger import logger
from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import UsageLimits

from src.core.chat import ChatSession, ProviderError, StreamEvent, error_message
from src.core.commands import GenerationIntent
from src.infrastructure.runtime import StageAgents, TurnRuntime
from src.ui import chat as ui
from src.ui import generation
from src.ui.generation_jobs import GenerationJob, GenerationJobs, GenerationRequest
from tests.test_generation import FakeMessage, FakeUserSession, SessionValue


def suppressed_connection_failure() -> ProviderError:
    refused = ConnectionRefusedError(111, "synthetic connection refused", None, 10061)
    timed_out = TimeoutError(110, "synthetic connection timed out")
    grouped = ExceptionGroup("multiple connection attempts failed", [
        refused, ExceptionGroup("nested attempts", [timed_out, refused]),
    ])
    connection = OSError("All connection attempts failed")
    connection.__cause__ = grouped
    try:
        raise connection
    except OSError:
        try:
            raise httpcore.ConnectError("All connection attempts failed") from None
        except httpcore.ConnectError as core_error:
            transport = httpx.ConnectError("All connection attempts failed")
            transport.__cause__ = core_error
            original = ProviderError("provider wrapper")
            original.__cause__ = transport
            return original


class GenerationDiagnosticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.terminal = StringIO()
        stack = ExitStack()
        self.addCleanup(stack.close)
        handler = logging.StreamHandler(self.terminal)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
        ))
        stack.enter_context(patch.object(logging.getLogger(), "handlers", [handler]))
        self.addCleanup(handler.close)
        self.assertTrue(logger.propagate)
        self.assertTrue(logger.isEnabledFor(logging.ERROR))

    def test_toast_and_terminal_traceback_when_model_raises_chained_error(self) -> None:
        # Given a real ChatSession and a local model that fails once.
        calls = 0
        cause = RuntimeError("underlying transport failure")

        async def stream_function(*_args: object) -> AsyncIterator[str]:
            nonlocal calls
            calls += 1
            raise ValueError("model wrapper") from cause
            yield "unreachable"

        session = ChatSession(
            "Tester", streaming=True,
            runtime=TurnRuntime(stage_agents=StageAgents(
                chatter=Agent(FunctionModel(stream_function=stream_function)),
                chatter_limits=UsageLimits(),
            )),
        )
        source = FakeMessage("source", content="private prompt sentinel")
        values: dict[str, SessionValue] = {"session": session, "message_blocks": []}
        jobs = GenerationJobs()

        async def exercise() -> None:
            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                # When the normal generation path consumes that failure.
                await generation.run(
                    GenerationIntent("send", source.content), source
                )
                # Then the toast and real terminal output retain the cause.
                toast.assert_awaited_once_with(
                    "模型请求失败：model wrapper -> underlying transport failure", "error"
                )
            await session.aclose()

        anyio.run(exercise)
        output = self.terminal.getvalue()
        self.assertEqual(output.count(" - ERROR - chainlit - "), 1)
        self.assertIn("Traceback (most recent call last)", output)
        self.assertIn("RuntimeError: underlying transport failure", output)
        self.assertIn("ValueError: model wrapper", output)
        self.assertNotIn(source.content, output)
        self.assertEqual(calls, 1)

    def test_original_error_and_one_log_when_failure_has_multiple_consumers(self) -> None:
        # Given a producer with an explicit cause.
        original = suppressed_connection_failure()
        cause = original.__cause__

        async def fail() -> AsyncIterator[StreamEvent]:
            raise original from cause
            yield StreamEvent.text("unreachable")

        session = ChatSession("Tester", streaming=False)

        async def exercise() -> None:
            with patch.object(session, "events", side_effect=lambda *a, **kw: fail()):
                job = GenerationJob(session, GenerationRequest("private prompt", (), False))
                job.start()
                # When failure completes with no subscriber, then is replayed twice.
                result = await job.wait()
                self.assertEqual(self.terminal.getvalue().count(" - ERROR - chainlit - "), 1)
                for _ in range(2):
                    with self.assertRaises(ProviderError) as caught:
                        async for _ in job.subscribe():
                            pass
                    self.assertIs(caught.exception, original)
                # Then the result retains the same exception and its cause.
                self.assertIs(result.error, original)
                self.assertIs(original.__cause__, cause)

        anyio.run(exercise)
        output = self.terminal.getvalue()
        self.assertEqual(output.count(" - ERROR - chainlit - "), 1)
        self.assertIn("synthetic connection refused", output)
        self.assertIn("synthetic connection timed out", output)

    def test_leaf_reasons_reach_toast_and_terminal_when_group_is_suppressed(self) -> None:
        original = suppressed_connection_failure()
        transport = original.__cause__
        assert transport is not None
        core_error = transport.__cause__
        assert core_error is not None
        connection = core_error.__context__
        assert connection is not None
        grouped = connection.__cause__
        self.assertTrue(core_error.__suppress_context__)
        session = ChatSession("Tester", streaming=False)
        source = FakeMessage("source", content="private prompt sentinel")
        values: dict[str, SessionValue] = {
            "session": session, "message_blocks": [], "session_id": "diagnostic-session",
        }
        jobs = GenerationJobs()
        calls = 0

        async def fail() -> AsyncIterator[StreamEvent]:
            nonlocal calls
            calls += 1
            raise original
            yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            with (
                patch.object(session, "events", side_effect=lambda *a, **kw: fail()),
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                await generation.run(GenerationIntent("send", source.content), source)
                result = jobs.terminal("diagnostic-session")
                assert result is not None
                self.assertIs(result.error, original)
                toast.assert_awaited_once()
                assert toast.await_args is not None
                toast_text = toast.await_args.args[0]
                output = self.terminal.getvalue()
                for text in (toast_text, output):
                    self.assertIn("synthetic connection refused", text)
                    self.assertIn("synthetic connection timed out", text)
                    self.assertIn("ConnectionRefusedError", text)
                    self.assertIn("TimeoutError", text)
                    self.assertIn("winerror=10061", text)
                    self.assertIn("errno=110", text)
            await session.aclose()

        anyio.run(exercise)
        self.assertIs(original.__cause__, transport)
        self.assertIs(transport.__cause__, core_error)
        self.assertIs(core_error.__context__, connection)
        self.assertIs(connection.__cause__, grouped)
        output = self.terminal.getvalue()
        self.assertEqual(output.count(" - ERROR - chainlit - "), 1)
        self.assertIn("Traceback (most recent call last)", output)
        self.assertNotIn(source.content, output)
        self.assertEqual(calls, 1)

    def test_cause_is_preserved_when_unexpected_producer_error_is_normalized(self) -> None:
        original = ValueError("unexpected producer failure")

        async def fail() -> AsyncIterator[StreamEvent]:
            raise original
            yield StreamEvent.text("unreachable")

        session = ChatSession("Tester", streaming=False)

        async def exercise() -> None:
            with patch.object(session, "events", side_effect=lambda *a, **kw: fail()):
                job = GenerationJob(session, GenerationRequest("prompt", (), False))
                job.start()
                result = await job.wait()
                self.assertIsInstance(result.error, ProviderError)
                assert result.error is not None
                self.assertIs(result.error.__cause__, original)

        anyio.run(exercise)
        self.assertEqual(self.terminal.getvalue().count(" - ERROR - chainlit - "), 1)
        self.assertIn("ValueError: unexpected producer failure", self.terminal.getvalue())

    def test_cancellation_is_quiet_when_generation_is_stopped(self) -> None:
        entered = anyio.Event()

        async def stream_function(*_args: object) -> AsyncIterator[str]:
            entered.set()
            await anyio.sleep_forever()
            yield "unreachable"

        session = ChatSession(
            "Tester", streaming=True,
            runtime=TurnRuntime(stage_agents=StageAgents(
                chatter=Agent(FunctionModel(stream_function=stream_function)),
                chatter_limits=UsageLimits(),
            )),
        )
        source = FakeMessage("source", content="prompt")
        values: dict[str, SessionValue] = {"session": session, "message_blocks": []}
        jobs = GenerationJobs()

        async def exercise() -> None:
            with (
                patch.object(generation, "generation_jobs", jobs),
                patch.object(generation.cl, "user_session", FakeUserSession(values)),
                patch.object(generation.cl, "Message", FakeMessage),
                patch.object(ui, "toast", AsyncMock()) as toast,
            ):
                async with anyio.create_task_group() as group:
                    group.start_soon(generation.run, GenerationIntent("send", "prompt"), source)
                    await entered.wait()
                    job = jobs.get(session)
                    assert job is not None
                    job.cancel()
                self.assertEqual((await job.wait()).status, "cancelled")
                toast.assert_not_awaited()
            await session.aclose()

        anyio.run(exercise)
        self.assertNotIn(" - ERROR - ", self.terminal.getvalue())


class ErrorMessageTests(unittest.TestCase):
    def test_nested_shared_leaves_survive_when_wrappers_fill_message_budget(self) -> None:
        error = suppressed_connection_failure()
        summary = error_message(error)
        self.assertIn("synthetic connection refused", summary)
        self.assertIn("synthetic connection timed out", summary)
        self.assertEqual(summary.count("synthetic connection refused"), 1)

    def test_group_cycle_and_blank_leaf_when_context_points_back_to_group(self) -> None:
        leaf = OSError()
        grouped = ExceptionGroup("attempts", [leaf, ValueError("detail")])
        leaf.__context__ = grouped
        self.assertIn("OSError", error_message(grouped))
        self.assertEqual(error_message(grouped).count("detail"), 1)

    def test_group_output_and_traversal_are_bounded_when_group_is_broad(self) -> None:
        grouped = ExceptionGroup("attempts", [
            OSError(index, f"leaf-{index}: " + "x" * 1000) for index in range(100)
        ])
        summary = error_message(grouped)
        self.assertIn("leaf-0:", summary)
        self.assertIn("leaf-1:", summary)
        self.assertNotIn("leaf-6:", summary)
        self.assertIn("[diagnostics truncated]", summary)
        self.assertLessEqual(len(summary), 2300)

    def test_summary_is_single_line_when_exception_contains_control_characters(self) -> None:
        summary = error_message(ValueError("failure\n\r\t\x1b[31m detail\x00"))
        self.assertNotIn("\n", summary)
        self.assertNotIn("\r", summary)
        self.assertNotIn("\x1b", summary)
        self.assertNotIn("\x00", summary)
        self.assertIn("detail", summary)
        self.assertEqual(error_message(ValueError("\x00\x1b")), "ValueError")

    def test_traversal_stops_when_cause_chain_exceeds_node_budget(self) -> None:
        visited: list[str] = []

        class CountedError(ValueError):
            def __str__(self) -> str:
                message = super().__str__()
                visited.append(message)
                return message

        errors = [CountedError(f"wrapper-{index}") for index in range(80)]
        for outer, inner in zip(errors, errors[1:]):
            outer.__cause__ = inner
        summary = error_message(errors[0])
        self.assertEqual(len(visited), 32)
        self.assertIn("wrapper-0 -> wrapper-1 -> wrapper-2", summary)
        self.assertIn("[diagnostics truncated]", summary)

    def test_chain_is_unique_and_bounded_when_causes_repeat(self) -> None:
        errors = [ValueError(text) for text in ("one", "one", "two", "three", "four")]
        for outer, inner in zip(errors, errors[1:]):
            outer.__cause__ = inner
        self.assertEqual(error_message(errors[0]), "one -> two -> three")

    def test_context_and_blank_fallback_when_chain_has_a_cycle(self) -> None:
        outer = ProviderError(" ")
        inner = RuntimeError("detail")
        outer.__context__ = inner
        inner.__cause__ = outer
        self.assertEqual(error_message(outer), "ProviderError -> detail")

    def test_explicit_cause_wins_when_context_also_exists(self) -> None:
        outer = ProviderError("wrapper")
        outer.__cause__ = RuntimeError("cause")
        outer.__context__ = ValueError("context")
        self.assertEqual(error_message(outer), "wrapper -> cause")
