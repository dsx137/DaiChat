from __future__ import annotations

import unittest
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeAlias

import anyio
from pydantic import ValidationError
from pydantic_ai import AgentRunResult
from pydantic_ai._agent_graph import GraphAgentState
from pydantic_ai.usage import UsageLimits
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from src.core.agent_trace import format_agent_trace
from src.core.chat import ChatSession, ProviderError, StreamEvent, error_message
from src.core.turns import ModReference
from src.infrastructure.mods import BackendCatalog, BackendEntry, ModPart
from src.infrastructure.runtime import AssemblerContext, ScriberPatchList


AgentOutput: TypeAlias = AssemblerContext | ScriberPatchList | str
AgentKeyword: TypeAlias = BackendCatalog | UsageLimits | Sequence[ModelMessage] | None


@dataclass(frozen=True, slots=True)
class _RunResult[OutputT: AgentOutput]:
    output: OutputT

    def new_messages(self) -> tuple[ModelMessage, ...]:
        return ()


class _Agent(Protocol):
    async def run(
        self, prompt: str, **kwargs: AgentKeyword
    ) -> _RunResult[AgentOutput]: ...


@dataclass(slots=True)
class _StageAgents:
    assembler: _Agent | None = None
    chatter: _Agent | None = None
    scriber: _Agent | None = None
    compactor: _Agent | None = None
    assembler_limits: UsageLimits = field(
        default_factory=lambda: UsageLimits(request_limit=1)
    )
    chatter_limits: UsageLimits = field(
        default_factory=lambda: UsageLimits(request_limit=1)
    )
    scriber_limits: UsageLimits = field(
        default_factory=lambda: UsageLimits(request_limit=1)
    )
    compactor_limits: UsageLimits = field(
        default_factory=lambda: UsageLimits(request_limit=1)
    )


@dataclass(slots=True)
class _Runtime:
    stage_agents: _StageAgents
    backend_catalog: BackendCatalog | None = None
    backend_agents_enabled: bool = True
    frontend_mod_expansion: str = ""

    async def aclose(self) -> None:
        return None


class ChatSessionTests(unittest.TestCase):
    def test_assembler_context_rejects_fact_crud(self) -> None:
        with self.assertRaises(ValidationError):
            AssemblerContext.model_validate({"add": ["obsolete"], "done": True})

    def test_error_message_preserves_provider_http_details(self) -> None:
        error = ModelHTTPError(
            429,
            "gemini-test",
            {"error": {"message": "quota exceeded"}},
        )

        message = error_message(error)

        self.assertIn("429", message)
        self.assertIn("gemini-test", message)
        self.assertIn("quota exceeded", message)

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
                self.backend_catalog = None

            async def aclose(self) -> None:
                self.closed = True

        previous = FakeRuntime()
        replacement = FakeRuntime()
        session = ChatSession("Tester", streaming=True, runtime=previous)
        session._backend_context.set_mods(("stale",))

        anyio.run(lambda: session.reconfigure(replacement, False, "system:\nnew system"))

        self.assertTrue(previous.closed)
        self.assertIs(session.runtime, replacement)
        self.assertFalse(session.streaming)
        self.assertEqual(session.system, "new system")
        self.assertEqual(session._backend_context.mods, ())

    def test_assembler_loaded_mods_and_state_reach_chatter(self) -> None:
        chatter_inputs: list[AgentKeyword] = []

        class FakeAgent:
            def __init__(self, name: str) -> None:
                self.name = name

            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AgentOutput]:
                del prompt
                if self.name == "assembler":
                    deps = kwargs["deps"]
                    assert isinstance(deps, BackendCatalog)
                    deps.load("Root", path="Child")
                    return _RunResult(AssemblerContext(done=True))
                if self.name == "chatter":
                    chatter_inputs.append(kwargs["message_history"])
                    return _RunResult("reply")
                if "deps" in kwargs:
                    raise AssertionError("Scriber must not receive backend Mod dependencies")
                return _RunResult(ScriberPatchList(operations=()))

        catalog = _catalog()
        runtime = _Runtime(
            stage_agents=_StageAgents(
                assembler=FakeAgent("assembler"),
                chatter=FakeAgent("chatter"),
                scriber=FakeAgent("scriber"),
                assembler_limits=UsageLimits(request_limit=1),
            ),
            backend_catalog=catalog,
        )
        session = ChatSession("Tester", streaming=False, runtime=runtime)

        events = anyio.run(lambda: _collect_events(session))

        self.assertEqual(
            [event.kind for event in events],
            ["step_start", "step_output", "text", "step_start", "step_output"],
        )
        event_text = "\n".join(event.content for event in events)
        self.assertIn("&quot;done&quot;:true", event_text.replace(" ", ""))
        self.assertIn("**Agent:** Assembler", event_text)
        self.assertIn("**Agent:** Scriber", event_text)
        self.assertEqual(
            session.conversation.current_mods(),
            (ModReference("Root"), ModReference("Root", ("Child",))),
        )
        self.assertIn("child info", repr(chatter_inputs[0]))
        self.assertIn('"state":{}', repr(chatter_inputs[0]))

    def test_assembler_runs_rounds_until_loaded_context_is_done(self) -> None:
        assembler_inputs: list[str] = []
        outputs = iter((AssemblerContext(), AssemblerContext(done=True)))

        class FakeAgent:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AssemblerContext]:
                assembler_inputs.append(prompt)
                if len(assembler_inputs) == 1:
                    deps = kwargs["deps"]
                    assert isinstance(deps, BackendCatalog)
                    deps.load("Root", path="Child")
                return _RunResult(next(outputs))

        class Chatter:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[str]:
                del prompt, kwargs
                return _RunResult("reply")

        class Scriber:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[ScriberPatchList]:
                del prompt, kwargs
                return _RunResult(ScriberPatchList(operations=()))

        session = _session_with_agents(
            FakeAgent(),
            Chatter(),
            Scriber(),
            request_limit=3,
        )

        anyio.run(lambda: _collect_events(session))

        self.assertEqual(len(assembler_inputs), 2)
        self.assertEqual(
            session.conversation.current_mods(),
            (ModReference("Root"), ModReference("Root", ("Child",))),
        )
        self.assertIn("child info", assembler_inputs[1])

    def test_assembler_stops_at_done_without_using_remaining_round_budget(self) -> None:
        calls = 0

        class FakeAgent:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AssemblerContext]:
                nonlocal calls
                del prompt, kwargs
                calls += 1
                return _RunResult(AssemblerContext(done=True))

        session = _session_with_agents(FakeAgent(), _ReplyAgent(), _ScriberAgent())

        anyio.run(lambda: _collect_events(session))

        self.assertEqual(calls, 1)

    def test_assembler_rounds_are_bounded_by_usage_request_limit(self) -> None:
        calls = 0

        class FakeAgent:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AssemblerContext]:
                nonlocal calls
                del prompt, kwargs
                calls += 1
                return _RunResult(AssemblerContext())

        session = _session_with_agents(
            FakeAgent(), _ReplyAgent(), _ScriberAgent(), request_limit=2
        )

        anyio.run(lambda: _collect_events(session))

        self.assertEqual(calls, 2)

    def test_assembler_failure_restores_loaded_mod_snapshot(self) -> None:
        class FakeAgent:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AssemblerContext]:
                del prompt
                deps = kwargs["deps"]
                assert isinstance(deps, BackendCatalog)
                deps.load("Root", path="Other")
                raise RuntimeError("assembler failed")

        session = _session_with_agents(FakeAgent(), _ReplyAgent(), _ScriberAgent())
        catalog = session.runtime.backend_catalog
        assert catalog is not None
        catalog.load("Root", path="Child")
        session._backend_context.set_mods(catalog.loaded_mods)
        turn_id = session.conversation.append_user("old")
        session.conversation.append_assistant(turn_id, "reply")
        prior = catalog.loaded_references
        session.conversation.record_snapshot(turn_id, prior)
        history = session.conversation.raw_history

        with self.assertRaises(ProviderError):
            anyio.run(lambda: _collect_events(session))

        self.assertEqual(session.conversation.raw_history, history)
        self.assertEqual(session.conversation.snapshots[0].mods, prior)
        self.assertEqual(catalog.loaded_references, prior)
        self.assertEqual(session._backend_context.mods, catalog.loaded_mods)

    def test_assembler_cancellation_restores_loaded_mod_snapshot(self) -> None:
        started = anyio.Event()
        cancelled = anyio.Event()

        class FakeAgent:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                started.set()
                await anyio.sleep_forever()
                raise AssertionError("unreachable")

        session = _session_with_agents(FakeAgent(), _ReplyAgent(), _ScriberAgent())
        catalog = session.runtime.backend_catalog
        assert catalog is not None
        catalog.load("Root", path="Child")
        session._backend_context.set_mods(catalog.loaded_mods)
        turn_id = session.conversation.append_user("old")
        session.conversation.append_assistant(turn_id, "reply")
        prior = catalog.loaded_references
        session.conversation.record_snapshot(turn_id, prior)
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
        self.assertEqual(session.conversation.snapshots[0].mods, prior)
        self.assertEqual(catalog.loaded_references, prior)
        self.assertEqual(session._backend_context.mods, catalog.loaded_mods)

    def test_stream_can_be_closed_by_a_different_task(self) -> None:
        session = _session_with_agents(
            _ReplyAgent(), _ReplyAgent(), _ScriberAgent()
        )

        async def drive() -> None:
            stream = session._events("hello", [])
            yielded = anyio.Event()
            closed = anyio.Event()

            async def advance() -> None:
                event = await anext(stream)
                self.assertEqual(event.kind, "step_start")
                yielded.set()
                await closed.wait()

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(advance)
                await yielded.wait()
                await stream.aclose()
                closed.set()

        anyio.run(drive)

    def test_format_agent_trace_includes_rounds_tools_and_structured_output(self) -> None:
        result = AgentRunResult(
            AssemblerContext(done=True),
            _state=GraphAgentState(
                message_history=[
                    ModelRequest(
                        instructions="Follow the backend catalog rules.",
                        parts=[
                            SystemPromptPart("Keep loaded context current."),
                            UserPromptPart("Inspect Root/Child."),
                        ],
                    ),
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                "load_backend_mod",
                                {"backend_id": "Root", "path": "Child"},
                                tool_call_id="call-1",
                            )
                        ]
                    ),
                    ModelRequest(
                        parts=[
                            ToolReturnPart(
                                "load_backend_mod",
                                "catalog contents",
                                tool_call_id="call-1",
                            )
                        ]
                    ),
                    ModelResponse(parts=[TextPart("No changes needed.")]),
                ]
            ),
        )

        trace = format_agent_trace("Assembler", '{"query":"mods"}', result)

        self.assertIn("**Agent:** Assembler", trace)
        self.assertIn("<summary>Input</summary>", trace)
        self.assertIn("{&quot;query&quot;:&quot;mods&quot;}", trace)
        self.assertIn("## Round 1", trace)
        self.assertIn("### Exchange 1", trace)
        self.assertIn("<details>", trace)
        self.assertIn("Round 1 request:", trace)
        self.assertIn("Round 2 response:", trace)
        self.assertIn("System message:\nKeep loaded context current.", trace)
        self.assertIn("User message:\nInspect Root/Child.", trace)
        self.assertIn("Tool call: load_backend_mod", trace)
        self.assertIn("&quot;backend_id&quot;:&quot;Root&quot;", trace)
        self.assertIn("Tool return: load_backend_mod (success)", trace)
        self.assertIn("Content:\ncatalog contents", trace)
        self.assertIn("&quot;done&quot;: true", trace)

    def test_disabled_backend_does_not_run_explicit_compaction(self) -> None:
        class FailingCompactor:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[str]:
                del prompt, kwargs
                raise AssertionError("disabled backend must not compact")

        session = ChatSession(
            "Tester",
            streaming=False,
            runtime=_Runtime(
                backend_agents_enabled=False,
                stage_agents=_StageAgents(compactor=FailingCompactor()),
            ),
        )
        turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(turn_id, "reply")
        second_turn_id = session.conversation.append_user("second")
        session.conversation.append_assistant(second_turn_id, "reply")

        result = anyio.run(lambda: session.compact(1))

        self.assertFalse(result.changed)
        self.assertEqual(result.warning, "History compaction requires backend agents.")

    def test_compaction_restores_loaded_mods_after_retaining_history(self) -> None:
        class FakeCompactor:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[str]:
                del prompt, kwargs
                return _RunResult("summary")

        catalog = _catalog()
        session = ChatSession(
            "Tester",
            streaming=False,
            runtime=_Runtime(
                backend_agents_enabled=True,
                stage_agents=_StageAgents(
                    compactor=FakeCompactor(),
                ),
                backend_catalog=catalog,
            ),
        )
        first_turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(first_turn_id, "first reply")
        session.conversation.record_snapshot(first_turn_id, (ModReference("Root"),))
        second_turn_id = session.conversation.append_user("second")
        session.conversation.append_assistant(second_turn_id, "second reply")
        retained = (ModReference("Root"), ModReference("Root", ("Child",)))
        session.conversation.record_snapshot(second_turn_id, retained)
        session._backend_context.set_mods(("stale",))

        result = anyio.run(lambda: session.compact(1))

        self.assertTrue(result.changed)
        self.assertEqual(session.conversation.current_mods(), retained)
        self.assertEqual(catalog.loaded_references, retained)
        self.assertEqual(session._backend_context.mods, catalog.loaded_mods)


async def _collect_events(session: ChatSession) -> list[StreamEvent]:
    return [event async for event in session.events("hello", [])]


def _session_with_agents(
    assembler: _Agent,
    chatter: _Agent,
    scriber: _Agent,
    *,
    request_limit: int = 2,
) -> ChatSession:
    catalog = _catalog()
    runtime = _Runtime(
        stage_agents=_StageAgents(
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


def _catalog() -> BackendCatalog:
    return BackendCatalog(
        (BackendEntry("Root", "Root", "Root description"),),
        {
            "Root": ModPart(
                name="Root",
                desc="Root description",
                info="root info",
                details=(
                    ModPart(name="Child", desc="Child description", info="child info"),
                    ModPart(name="Other", desc="Other description", info="other info"),
                ),
            )
        },
    )


class _ReplyAgent:
    async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[str]:
        del prompt, kwargs
        return _RunResult("reply")


class _ScriberAgent:
    async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[ScriberPatchList]:
        del prompt, kwargs
        return _RunResult(ScriberPatchList(operations=()))
