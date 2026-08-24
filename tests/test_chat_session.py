from __future__ import annotations

import unittest
from types import SimpleNamespace

import anyio
from pydantic_ai import AgentRunResult
from pydantic_ai._agent_graph import GraphAgentState
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from src.core.agent_trace import format_agent_trace
from src.core.backend_context import FactUpdate
from src.core.chat import ChatSession, ProviderError
from src.infrastructure.mods import BackendCatalog, BackendEntry
from src.infrastructure.runtime import AssemblerContext


class ChatSessionTests(unittest.TestCase):
    def test_clear_history_removes_conversation_records(self) -> None:
        session = ChatSession("Tester", streaming=False)
        turn_id = session.conversation.append_user("hello")
        session.conversation.append_assistant(turn_id, "reply")

        anyio.run(session.clear_history)

        self.assertEqual(session.conversation.raw_history, ())

    def test_reconfigure_closes_old_runtime_and_resets_backend_context(self) -> None:
        class FakeRuntime:
            def __init__(self) -> None:
                self.closed = False

            async def aclose(self) -> None:
                self.closed = True

        previous = FakeRuntime()
        replacement = FakeRuntime()
        session = ChatSession("Tester", streaming=True, runtime=previous)
        session._backend_context.replace_facts(("stale",))

        anyio.run(lambda: session.reconfigure(replacement, False, "system:\nnew system"))

        self.assertTrue(previous.closed)
        self.assertIs(session.runtime, replacement)
        self.assertFalse(session.streaming)
        self.assertEqual(session.system, "new system")
        self.assertEqual(session._backend_context.retrieved_facts, ())

    def test_assembler_changes_reach_chatter_and_done_is_an_event(self) -> None:
        chatter_inputs: list[object] = []

        class FakeAgent:
            def __init__(self, name: str) -> None:
                self.name = name

            async def run(self, *args: object, **kwargs: object) -> object:
                if self.name == "assembler":
                    return SimpleNamespace(
                        output=AssemblerContext(add=("remember this",), done=True),
                        new_messages=lambda: (),
                    )
                if self.name == "chatter":
                    chatter_inputs.append(kwargs["message_history"])
                    return SimpleNamespace(output="reply", new_messages=lambda: ())
                return SimpleNamespace(
                    output=SimpleNamespace(operations=()),
                    new_messages=lambda: (),
                )

        catalog = BackendCatalog(
            (BackendEntry("facts.txt", "Facts"),),
            {},
        )
        runtime = SimpleNamespace(
            stage_agents=SimpleNamespace(
                assembler=FakeAgent("assembler"),
                chatter=FakeAgent("chatter"),
                scriber=FakeAgent("scriber"),
                assembler_limits=None,
                chatter_limits=None,
                scriber_limits=None,
            ),
            backend_catalog=catalog,
            backend_agents_enabled=True,
            frontend_mod_expansion="",
        )
        session = ChatSession("Tester", streaming=False, runtime=runtime)

        events = anyio.run(lambda: _collect_events(session))

        self.assertEqual(
            [event.kind for event in events],
            ["step_start", "step_output", "text", "step_start", "step_output"],
        )
        event_text = "\n".join(event.content for event in events)
        self.assertIn('"done":true', event_text.replace(" ", ""))
        self.assertIn("Agent: Assembler", event_text)
        self.assertIn("Agent: Scriber", event_text)
        self.assertEqual(session.conversation.current_facts(), ("remember this",))
        self.assertIn("remember this", repr(chatter_inputs[0]))

    def test_assembler_runs_rounds_until_done_and_applies_crud(self) -> None:
        assembler_inputs: list[str] = []
        outputs = iter(
            (
                AssemblerContext(
                    add=("added",),
                    update=(FactUpdate("rename", "renamed"),),
                    delete=("remove",),
                ),
                AssemblerContext(add=("second round",), done=True),
            )
        )

        class FakeAgent:
            async def run(self, prompt: str, **kwargs: object) -> object:
                del kwargs
                assembler_inputs.append(prompt)
                return SimpleNamespace(output=next(outputs), new_messages=lambda: ())

        class Chatter:
            async def run(self, *args: object, **kwargs: object) -> object:
                del args, kwargs
                return SimpleNamespace(output="reply", new_messages=lambda: ())

        class Scriber:
            async def run(self, *args: object, **kwargs: object) -> object:
                del args, kwargs
                return SimpleNamespace(
                    output=SimpleNamespace(operations=()), new_messages=lambda: ()
                )

        session = _session_with_agents(
            FakeAgent(),
            Chatter(),
            Scriber(),
            request_limit=3,
        )
        session._backend_context.replace_facts(("keep", "rename", "remove"))

        anyio.run(lambda: _collect_events(session))

        self.assertEqual(len(assembler_inputs), 2)
        self.assertIn("renamed", assembler_inputs[1])
        self.assertNotIn("remove", assembler_inputs[1])
        self.assertEqual(
            session.conversation.current_facts(),
            ("keep", "renamed", "added", "second round"),
        )

    def test_assembler_stops_at_done_without_using_remaining_round_budget(self) -> None:
        calls = 0

        class FakeAgent:
            async def run(self, *args: object, **kwargs: object) -> object:
                nonlocal calls
                del args, kwargs
                calls += 1
                return SimpleNamespace(
                    output=AssemblerContext(done=True), new_messages=lambda: ()
                )

        session = _session_with_agents(FakeAgent(), _ReplyAgent(), _ScriberAgent())

        anyio.run(lambda: _collect_events(session))

        self.assertEqual(calls, 1)

    def test_assembler_rounds_are_bounded_by_usage_request_limit(self) -> None:
        calls = 0

        class FakeAgent:
            async def run(self, *args: object, **kwargs: object) -> object:
                nonlocal calls
                del args, kwargs
                calls += 1
                return SimpleNamespace(
                    output=AssemblerContext(add=(f"fact-{calls}",)),
                    new_messages=lambda: (),
                )

        session = _session_with_agents(
            FakeAgent(), _ReplyAgent(), _ScriberAgent(), request_limit=2
        )

        anyio.run(lambda: _collect_events(session))

        self.assertEqual(calls, 2)

    def test_assembler_failure_restores_backend_snapshot(self) -> None:
        class FakeAgent:
            async def run(self, *args: object, **kwargs: object) -> object:
                del args, kwargs
                raise RuntimeError("assembler failed")

        session = _session_with_agents(FakeAgent(), _ReplyAgent(), _ScriberAgent())
        session._backend_context.replace_facts(("prior",))
        turn_id = session.conversation.append_user("old")
        session.conversation.append_assistant(turn_id, "reply")
        session.conversation.record_snapshot(turn_id, ("prior",))
        history = session.conversation.raw_history

        with self.assertRaises(ProviderError):
            anyio.run(lambda: _collect_events(session))

        self.assertEqual(session.conversation.raw_history, history)
        self.assertEqual(session.conversation.snapshots[0].facts, ("prior",))
        self.assertEqual(session._backend_context.retrieved_facts, ("prior",))

    def test_assembler_cancellation_restores_backend_snapshot(self) -> None:
        started = anyio.Event()
        cancelled = anyio.Event()

        class FakeAgent:
            async def run(self, *args: object, **kwargs: object) -> object:
                del args, kwargs
                started.set()
                await anyio.sleep_forever()
                raise AssertionError("unreachable")

        session = _session_with_agents(FakeAgent(), _ReplyAgent(), _ScriberAgent())
        session._backend_context.replace_facts(("prior",))
        turn_id = session.conversation.append_user("old")
        session.conversation.append_assistant(turn_id, "reply")
        session.conversation.record_snapshot(turn_id, ("prior",))
        history = session.conversation.raw_history

        async def drive() -> None:
            async def consume() -> None:
                try:
                    await _collect_events(session)
                finally:
                    cancelled.set()

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(consume)
                await started.wait()
                session.cancel()
                await cancelled.wait()

        anyio.run(drive)

        self.assertEqual(session.conversation.raw_history, history)
        self.assertEqual(session.conversation.snapshots[0].facts, ("prior",))
        self.assertEqual(session._backend_context.retrieved_facts, ("prior",))

    def test_format_agent_trace_includes_rounds_tools_and_structured_output(self) -> None:
        result = AgentRunResult(
            AssemblerContext(done=True),
            _state=GraphAgentState(
                message_history=[
                    ModelRequest(
                        instructions="Follow the backend catalog rules.",
                        parts=[
                            SystemPromptPart("Keep facts current."),
                            UserPromptPart("Inspect facts.txt."),
                        ],
                    ),
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                "read_backend_mod",
                                {"path": "facts.txt"},
                                tool_call_id="call-1",
                            )
                        ]
                    ),
                    ModelRequest(
                        parts=[
                            ToolReturnPart(
                                "read_backend_mod",
                                "catalog contents",
                                tool_call_id="call-1",
                            )
                        ]
                    ),
                    ModelResponse(parts=[TextPart("No changes needed.")]),
                ]
            ),
        )

        trace = format_agent_trace("Assembler", '{"query":"facts"}', result)

        self.assertIn("Agent: Assembler", trace)
        self.assertIn("Input:\n{\"query\":\"facts\"}", trace)
        self.assertIn("Round 1 request:", trace)
        self.assertIn("Round 2 response:", trace)
        self.assertIn("System message:\nKeep facts current.", trace)
        self.assertIn("User message:\nInspect facts.txt.", trace)
        self.assertIn("Tool call: read_backend_mod", trace)
        self.assertIn('"path":"facts.txt"', trace)
        self.assertIn("Tool return: read_backend_mod (success)", trace)
        self.assertIn("Content:\ncatalog contents", trace)
        self.assertIn('"done": true', trace)

    def test_disabled_backend_does_not_run_explicit_compaction(self) -> None:
        class FailingCompactor:
            async def run(self, *args: object, **kwargs: object) -> object:
                raise AssertionError("disabled backend must not compact")

        session = ChatSession(
            "Tester",
            streaming=False,
            runtime=SimpleNamespace(
                backend_agents_enabled=False,
                stage_agents=SimpleNamespace(compactor=FailingCompactor()),
            ),
        )
        turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(turn_id, "reply")
        second_turn_id = session.conversation.append_user("second")
        session.conversation.append_assistant(second_turn_id, "reply")

        result = anyio.run(lambda: session.compact(1))

        self.assertFalse(result.changed)
        self.assertEqual(result.warning, "History compaction requires backend agents.")

    def test_compaction_refreshes_backend_facts_after_retaining_history(self) -> None:
        class FakeCompactor:
            async def run(self, *args: object, **kwargs: object) -> object:
                return SimpleNamespace(output="summary")

        session = ChatSession(
            "Tester",
            streaming=False,
            runtime=SimpleNamespace(
                backend_agents_enabled=True,
                stage_agents=SimpleNamespace(
                    compactor=FakeCompactor(),
                    compactor_limits=None,
                ),
            ),
        )
        first_turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(first_turn_id, "first reply")
        session.conversation.record_snapshot(first_turn_id, ("old fact",))
        second_turn_id = session.conversation.append_user("second")
        session.conversation.append_assistant(second_turn_id, "second reply")
        session.conversation.record_snapshot(second_turn_id, ("retained fact",))
        session._backend_context.replace_facts(("stale fact",))

        result = anyio.run(lambda: session.compact(1))

        self.assertTrue(result.changed)
        self.assertEqual(session.conversation.current_facts(), ("retained fact",))
        self.assertEqual(session._backend_context.retrieved_facts, ("retained fact",))


async def _collect_events(session: ChatSession) -> list[object]:
    return [event async for event in session.events("hello", [])]


def _session_with_agents(
    assembler: object,
    chatter: object,
    scriber: object,
    *,
    request_limit: int = 2,
) -> ChatSession:
    catalog = BackendCatalog((BackendEntry("facts.txt", "Facts"),), {})
    runtime = SimpleNamespace(
        stage_agents=SimpleNamespace(
            assembler=assembler,
            chatter=chatter,
            scriber=scriber,
            assembler_limits=UsageLimits(request_limit=request_limit),
            chatter_limits=UsageLimits(request_limit=1),
            scriber_limits=UsageLimits(request_limit=1),
        ),
        backend_catalog=catalog,
        backend_agents_enabled=True,
        frontend_mod_expansion="",
    )
    return ChatSession("Tester", streaming=False, runtime=runtime)


class _ReplyAgent:
    async def run(self, *args: object, **kwargs: object) -> object:
        del args, kwargs
        return SimpleNamespace(output="reply", new_messages=lambda: ())


class _ScriberAgent:
    async def run(self, *args: object, **kwargs: object) -> object:
        del args, kwargs
        return SimpleNamespace(output=SimpleNamespace(operations=()), new_messages=lambda: ())
