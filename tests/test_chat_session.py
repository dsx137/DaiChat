from __future__ import annotations

import json
import unittest
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeAlias

import anyio
from pydantic import ValidationError
from pydantic_ai import Agent, AgentRunResult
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
from pydantic_ai.models.function import AgentInfo, DeltaThinkingPart, FunctionModel

from src.core.agent_trace import format_agent_trace
from src.core.chat import INTERRUPTED, ChatSession, ProviderError, StreamEvent, error_message
from src.core.commands import process_command
from src.core.turns import (
    AssistantTurn,
    DeleteOperation,
    JsonObject,
    MergeOperation,
    ModReference,
    SetOperation,
    TurnId,
    UserTurn,
)
from src.infrastructure.mods import BackendEntry, ModCatalog, ModPart
from src.infrastructure.runtime import (
    AssemblerContext,
    ScriberPatchList,
)


AgentOutput: TypeAlias = AssemblerContext | ScriberPatchList | str
AgentKeyword: TypeAlias = ModCatalog | UsageLimits | Sequence[ModelMessage] | None


class ExpectedProviderFailure(Exception):
    pass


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
    backend_agents_enabled: bool = True
    frontend_mod_expansion: str = ""

    async def aclose(self) -> None:
        return None


class ChatSessionTests(unittest.TestCase):
    def test_streaming_chatter_emits_thinking_before_text(self) -> None:
        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaThinkingPart]]:
            del messages, info
            yield {0: DeltaThinkingPart(content="reasoning ")}
            yield {0: DeltaThinkingPart(content="details")}
            yield "answer"

        chatter = Agent(FunctionModel(stream_function=stream), output_type=str)
        runtime = _Runtime(
            stage_agents=_StageAgents(chatter=chatter),
            backend_agents_enabled=False,
        )
        session = ChatSession(
            "Tester", streaming=True, runtime=runtime, catalog=_catalog()
        )

        events = anyio.run(lambda: _collect_events(session))

        self.assertEqual(
            events,
            [
                StreamEvent.thinking("reasoning "),
                StreamEvent.thinking("details"),
                StreamEvent.text("answer"),
            ],
        )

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
        catalog = _catalog()
        session = ChatSession("Tester", streaming=False, catalog=catalog)
        turn_id = session.conversation.append_user("hello")
        session.conversation.append_assistant(turn_id, "reply")
        catalog.load("Root", path=("Child",))

        anyio.run(session.clear_history)

        self.assertEqual(session.conversation.raw_history, ())
        self.assertIs(session._backend_context.catalog, catalog)
        self.assertEqual(catalog.loaded_references, (ModReference("Root"),))

    def test_go_back_restores_context_owned_catalog_from_history(self) -> None:
        catalog = _catalog()
        session = ChatSession("Tester", streaming=False, catalog=catalog)
        first_turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(first_turn_id, "first reply")
        session.conversation.record_snapshot(first_turn_id, (ModReference("Root"),))
        second_turn_id = session.conversation.append_user("second")
        session.conversation.append_assistant(second_turn_id, "second reply")
        retained = (ModReference("Root"), ModReference("Root", ("Child",)))
        session.conversation.record_snapshot(second_turn_id, retained)
        catalog.restore(retained)

        changed = anyio.run(session.go_back)

        self.assertTrue(changed)
        self.assertEqual(catalog.loaded_references, (ModReference("Root"),))

    def test_request_failure_then_back_restores_retained_turn_context(self) -> None:
        class FailingAssembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt
                deps = kwargs["deps"]
                assert isinstance(deps, ModCatalog)
                deps.load("Root", path=("Other",))
                raise ExpectedProviderFailure("assembler failed")

        session = _session_with_agents(
            FailingAssembler(), _ReplyAgent(), _ScriberAgent()
        )
        catalog = session._backend_context.catalog
        first_turn_id = session.conversation.append_user("first")
        session.conversation.state = {"chapter": 1}
        session.conversation.append_assistant(first_turn_id, "first reply")
        session.conversation.record_snapshot(first_turn_id, (ModReference("Root"),))
        catalog.load("Root", path=("Child",))
        second_mods = catalog.loaded_references
        second_turn_id = session.conversation.append_user("second")
        session.conversation.state = {"chapter": 2}
        session.conversation.append_assistant(second_turn_id, "second reply")
        session.conversation.record_snapshot(second_turn_id, second_mods)
        session._backend_context.sync(
            session.conversation, current_reply="second reply"
        )
        raw_history_before_failure = session.conversation.raw_history
        snapshots_before_failure = tuple(session.conversation.snapshots)

        with self.assertRaises(ProviderError):
            anyio.run(lambda: _collect_events(session))

        failed_turn_id = session.conversation.raw_history[-1].turn_id
        self.assertEqual(
            session.conversation.raw_history,
            (*raw_history_before_failure, UserTurn(failed_turn_id, "hello")),
        )
        self.assertEqual(session.conversation.snapshots, list(snapshots_before_failure))
        self.assertEqual(session.conversation.state, {"chapter": 2})
        self.assertEqual(catalog.loaded_references, second_mods)

        changed = anyio.run(session.go_back)

        self.assertTrue(changed)
        self.assertEqual(session.conversation.raw_history, raw_history_before_failure)
        self.assertEqual(session.conversation.snapshots, list(snapshots_before_failure))
        self.assertEqual(session.conversation.state, {"chapter": 2})
        self.assertEqual(catalog.loaded_references, second_mods)
        self.assertEqual(
            session._backend_context.conversation_history,
            (
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "first reply"},
                {"role": "user", "content": "second"},
                {"role": "assistant", "content": "second reply"},
            ),
        )
        self.assertEqual(session._backend_context.state, {"chapter": 2})
        self.assertEqual(session._backend_context.current_reply, "second reply")

    def test_staged_request_failure_keeps_user_only_turn(self) -> None:
        class FailingAssembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                raise ExpectedProviderFailure("assembler failed")

        session = _session_with_agents(
            FailingAssembler(), _ReplyAgent(), _ScriberAgent()
        )
        turn_id = anyio.run(lambda: session.stage_user_request("hello", []))

        with self.assertRaises(ProviderError):
            anyio.run(lambda: _collect_events(session, staged_turn_id=turn_id))

        self.assertEqual(
            session.conversation.raw_history,
            (UserTurn(turn_id, "hello"),),
        )
        self.assertEqual(session.conversation.snapshots, [])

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

    def test_staged_request_cancel_before_text_keeps_user_only_turn(self) -> None:
        started = anyio.Event()

        class WaitingAssembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                started.set()
                await anyio.sleep_forever()
                raise AssertionError("unreachable")

        session = _session_with_agents(
            WaitingAssembler(), _ReplyAgent(), _ScriberAgent()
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
            (UserTurn(turn_id, "hello"),),
        )
        self.assertEqual(session.conversation.snapshots, [])

    def test_staged_request_cancel_after_text_keeps_interrupted_reply(self) -> None:
        started = anyio.Event()

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str]:
            del messages, info
            yield "partial"
            started.set()
            await anyio.sleep_forever()

        chatter = Agent(FunctionModel(stream_function=stream), output_type=str)
        session = ChatSession(
            "Tester",
            streaming=True,
            runtime=_Runtime(
                stage_agents=_StageAgents(chatter=chatter),
                backend_agents_enabled=False,
            ),
            catalog=_catalog(),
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
        self.assertEqual(
            [snapshot.turn_id for snapshot in session.conversation.snapshots],
            [turn_id],
        )

    def test_staged_request_failure_after_text_discards_partial_reply(self) -> None:
        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str]:
            del messages, info
            yield "partial"
            raise ExpectedProviderFailure("provider failed")

        chatter = Agent(FunctionModel(stream_function=stream), output_type=str)
        session = ChatSession(
            "Tester",
            streaming=True,
            runtime=_Runtime(
                stage_agents=_StageAgents(chatter=chatter),
                backend_agents_enabled=False,
            ),
            catalog=_catalog(),
        )
        turn_id = anyio.run(lambda: session.stage_user_request("hello", []))

        with self.assertRaises(ProviderError):
            anyio.run(lambda: _collect_events(session, staged_turn_id=turn_id))

        self.assertEqual(
            session.conversation.raw_history,
            (UserTurn(turn_id, "hello"),),
        )
        self.assertEqual(session.conversation.snapshots, [])

    def test_continuation_cancel_after_text_keeps_interrupted_extension(self) -> None:
        started = anyio.Event()

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str]:
            del messages, info
            yield " continuation"
            started.set()
            await anyio.sleep_forever()

        chatter = Agent(FunctionModel(stream_function=stream), output_type=str)
        session = ChatSession(
            "Tester",
            streaming=True,
            runtime=_Runtime(
                stage_agents=_StageAgents(chatter=chatter),
                backend_agents_enabled=False,
            ),
            catalog=_catalog(),
        )
        turn_id = session.conversation.append_user("hello")
        session.conversation.append_assistant(turn_id, "reply")

        async def drive() -> None:
            async def consume() -> None:
                await _collect_events(
                    session,
                    continuing=True,
                    continuation_turn_id=turn_id,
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
        self.assertEqual(
            session._backend_context.current_reply,
            f"reply continuation{INTERRUPTED}",
        )

    def test_reconfigure_closes_old_runtime_and_resets_backend_context(self) -> None:
        class FakeRuntime:
            def __init__(self) -> None:
                self.closed = False

            async def aclose(self) -> None:
                self.closed = True

        previous = FakeRuntime()
        replacement = FakeRuntime()
        initial_catalog = _catalog()
        replacement_catalog = _catalog()
        session = ChatSession(
            "Tester", streaming=True, runtime=previous, catalog=initial_catalog
        )
        initial_catalog.load("Root", path=("Child",))

        anyio.run(
            lambda: session.reconfigure(
                replacement, replacement_catalog, False, "system:\nnew system"
            )
        )

        self.assertTrue(previous.closed)
        self.assertIs(session.runtime, replacement)
        self.assertFalse(session.streaming)
        self.assertEqual(session.system, "new system")
        self.assertIs(session._backend_context.catalog, replacement_catalog)
        self.assertEqual(replacement_catalog.loaded_references, (ModReference("Root"),))

    def test_assembler_mod_tree_and_state_reach_chatter(self) -> None:
        chatter_inputs: list[AgentKeyword] = []
        test_case = self

        class FakeAgent:
            def __init__(self, name: str) -> None:
                self.name = name

            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AgentOutput]:
                del prompt
                if self.name == "assembler":
                    deps = kwargs["deps"]
                    assert isinstance(deps, ModCatalog)
                    test_case.assertIs(deps, catalog)
                    test_case.assertEqual(
                        deps.loaded_references, (ModReference("Root"),)
                    )
                    deps.load("Root", path=("Child",))
                    test_case.assertEqual(
                        deps.loaded_references,
                        (ModReference("Root"), ModReference("Root", ("Child",))),
                    )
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
        )
        session = ChatSession("Tester", streaming=False, runtime=runtime, catalog=catalog)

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
        self.assertIs(session._backend_context.catalog, catalog)

    def test_direct_replacement_uses_context_catalog_for_branch(self) -> None:
        observed: list[tuple[ModReference, ...]] = []

        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt
                deps = kwargs["deps"]
                assert isinstance(deps, ModCatalog)
                observed.append(deps.loaded_references)
                deps.load("Root", path=("Other",))
                return _RunResult(AssemblerContext(done=True))

        session = _session_with_agents(Assembler(), _ReplyAgent(), _ScriberAgent())
        catalog = session._backend_context.catalog
        before_target = (ModReference("Root"), ModReference("Root", ("Child",)))
        catalog.restore(before_target)
        first_turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(first_turn_id, "first reply")
        session.conversation.record_snapshot(first_turn_id, before_target)
        replaced = (ModReference("Root"), ModReference("Root", ("Other",)))
        catalog.restore(replaced)
        replaced_turn_id = session.conversation.append_user("second")
        session.conversation.append_assistant(replaced_turn_id, "second reply")
        session.conversation.record_snapshot(replaced_turn_id, replaced)

        anyio.run(
            lambda: _collect_events(session, replacement_turn_id=replaced_turn_id)
        )

        expected = (*before_target, ModReference("Root", ("Other",)))
        self.assertEqual(observed, [before_target])
        self.assertIs(session._backend_context.catalog, catalog)
        self.assertEqual(catalog.loaded_references, expected)
        self.assertEqual(session.conversation.current_mods(), expected)
        self.assertNotIn(
            replaced_turn_id,
            {record.turn_id for record in session.conversation.raw_history},
        )

    def test_continuation_uses_context_catalog_for_branch(self) -> None:
        observed: list[tuple[ModReference, ...]] = []

        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt
                deps = kwargs["deps"]
                assert isinstance(deps, ModCatalog)
                observed.append(deps.loaded_references)
                deps.load("Root", path=("Other",))
                return _RunResult(AssemblerContext(done=True))

        session = _session_with_agents(Assembler(), _ReplyAgent(), _ScriberAgent())
        catalog = session._backend_context.catalog
        continued = (ModReference("Root"), ModReference("Root", ("Child",)))
        catalog.restore(continued)
        continued_turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(continued_turn_id, "first reply")
        session.conversation.record_snapshot(continued_turn_id, continued)
        branch = (ModReference("Root"), ModReference("Root", ("Other",)))
        catalog.restore(branch)
        branch_turn_id = session.conversation.append_user("second")
        session.conversation.append_assistant(branch_turn_id, "second reply")
        session.conversation.record_snapshot(branch_turn_id, branch)

        anyio.run(
            lambda: _collect_events(
                session, continuing=True, continuation_turn_id=continued_turn_id
            )
        )

        expected = (*continued, ModReference("Root", ("Other",)))
        self.assertEqual(observed, [continued])
        self.assertIs(session._backend_context.catalog, catalog)
        self.assertEqual(catalog.loaded_references, expected)
        self.assertEqual(session.conversation.current_mods(), expected)
        self.assertEqual(
            tuple(record.turn_id for record in session.conversation.raw_history),
            (continued_turn_id, continued_turn_id),
        )

    def test_reply_command_exposes_applied_scriber_operations(self) -> None:
        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                return _RunResult(AssemblerContext(done=True))

        class Scriber:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[ScriberPatchList]:
                del prompt, kwargs
                return _RunResult(
                    ScriberPatchList(
                        operations=(
                            SetOperation("/profile/name", "Nia"),
                            MergeOperation("/profile", {"level": 2}),
                            DeleteOperation("/legacy"),
                        )
                    )
                )

        session = _session_with_agents(Assembler(), _ReplyAgent(), Scriber())
        session.conversation.state = {"legacy": "obsolete"}
        previous_turn_id = session.conversation.append_user("previous")
        session.conversation.append_assistant(previous_turn_id, "previous reply")
        turn_id = session.conversation.append_user("current")
        session.conversation.append_assistant(turn_id, "current reply")

        result = anyio.run(lambda: process_command(session, "/reply replacement"))

        assert result.message is not None
        self.assertTrue(result.message.startswith("Reply changed."))
        self.assertEqual(session.conversation.messages()[-1].content, "replacement")
        self.assertEqual(session.conversation.state, {"profile": {"name": "Nia", "level": 2}})
        self.assertEqual(session.conversation.snapshots[-1].state, session.conversation.state)
        trace_index = result.message.index("**Agent:** Scriber")
        for detail in (
            "`set` `/profile/name`",
            '```json\n"Nia"\n```',
            "`merge` `/profile`",
            '"level": 2',
            "`delete` `/legacy`",
        ):
            self.assertLess(result.message.index(detail), trace_index)
        for path in ("/profile/name", "/profile", "/legacy"):
            self.assertEqual(result.message.count(f"`{path}`"), 1)
        self.assertNotIn("<summary>Round result</summary>", result.message)

    def test_reply_command_patch_failure_keeps_state_and_hides_scriber_summary(self) -> None:
        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                return _RunResult(AssemblerContext(done=True))

        class Scriber:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[ScriberPatchList]:
                del prompt, kwargs
                return _RunResult(
                    ScriberPatchList(
                        operations=(
                            SetOperation("/staged", "value"),
                            SetOperation("", "invalid"),
                        )
                    )
                )

        session = _session_with_agents(Assembler(), _ReplyAgent(), Scriber())
        expected_state = {"legacy": "unchanged"}
        session.conversation.state = expected_state
        previous_turn_id = session.conversation.append_user("previous")
        session.conversation.append_assistant(previous_turn_id, "previous reply")
        turn_id = session.conversation.append_user("current")
        session.conversation.append_assistant(turn_id, "current reply")

        result = anyio.run(lambda: process_command(session, "/reply replacement"))

        self.assertEqual(result.message, "State update failed; the reply was kept.")
        self.assertEqual(session.conversation.messages()[-1].content, "replacement")
        self.assertEqual(session.conversation.state, expected_state)
        self.assertEqual(session.conversation.snapshots[-1].state, expected_state)
        self.assertNotIn("`set` `/staged`", result.message)
        self.assertNotIn("**Agent:** Scriber", result.message)

    def test_scriber_step_output_exposes_applied_patch_operations(self) -> None:
        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                return _RunResult(AssemblerContext(done=True))

        class Scriber:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[ScriberPatchList]:
                del prompt, kwargs
                return _RunResult(
                    ScriberPatchList(
                        operations=(
                            SetOperation("/profile/name", "Nia"),
                            MergeOperation("/profile", {"level": 2}),
                            DeleteOperation("/legacy"),
                        )
                    )
                )

        session = _session_with_agents(Assembler(), _ReplyAgent(), Scriber())
        session.conversation.state = {"legacy": "obsolete"}

        events = anyio.run(lambda: _collect_events(session))

        scriber_output = events[-1].content
        self.assertEqual(events[-1].kind, "step_output")
        self.assertIn("`set` `/profile/name`", scriber_output)
        self.assertIn("```json\n\"Nia\"\n```", scriber_output)
        self.assertIn("`merge` `/profile`", scriber_output)
        self.assertIn('"level": 2', scriber_output)
        self.assertIn("`delete` `/legacy`", scriber_output)
        self.assertEqual(session.conversation.state, {"profile": {"name": "Nia", "level": 2}})
        trace_index = scriber_output.index("**Agent:** Scriber")
        for detail in (
            "`set` `/profile/name`",
            '```json\n"Nia"\n```',
            "`merge` `/profile`",
            '"level": 2',
            "`delete` `/legacy`",
        ):
            self.assertLess(scriber_output.index(detail), trace_index)
        for path in ("/profile/name", "/profile", "/legacy"):
            self.assertEqual(scriber_output.count(f"`{path}`"), 1)
        self.assertNotIn("<summary>Round result</summary>", scriber_output)

    def test_continuation_scriber_step_output_exposes_applied_patch_operations(self) -> None:
        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                return _RunResult(AssemblerContext(done=True))

        class Scriber:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[ScriberPatchList]:
                del prompt, kwargs
                return _RunResult(
                    ScriberPatchList(
                        operations=(
                            SetOperation("/profile/name", "Nia"),
                            MergeOperation("/profile", {"level": 2}),
                            DeleteOperation("/legacy"),
                        )
                    )
                )

        session = _session_with_agents(Assembler(), _ReplyAgent(), Scriber())
        session.conversation.state = {"legacy": "obsolete"}
        previous_turn_id = session.conversation.append_user("previous")
        session.conversation.append_assistant(previous_turn_id, "previous reply")
        turn_id = session.conversation.append_user("current")
        session.conversation.append_assistant(turn_id, "current reply")

        events = anyio.run(
            lambda: _collect_events(
                session, continuing=True, continuation_turn_id=turn_id
            )
        )

        scriber_output = events[-1].content
        self.assertEqual(events[-1].kind, "step_output")
        self.assertEqual(session.conversation.state, {"profile": {"name": "Nia", "level": 2}})
        self.assertEqual(session.conversation.snapshots[-1].state, session.conversation.state)
        trace_index = scriber_output.index("**Agent:** Scriber")
        for detail in (
            "`set` `/profile/name`",
            '```json\n"Nia"\n```',
            "`merge` `/profile`",
            '"level": 2',
            "`delete` `/legacy`",
        ):
            self.assertLess(scriber_output.index(detail), trace_index)
        for path in ("/profile/name", "/profile", "/legacy"):
            self.assertEqual(scriber_output.count(f"`{path}`"), 1)
        self.assertNotIn("<summary>Round result</summary>", scriber_output)

    def test_scriber_step_output_marks_empty_operations(self) -> None:
        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                return _RunResult(AssemblerContext(done=True))

        session = _session_with_agents(Assembler(), _ReplyAgent(), _ScriberAgent())

        events = anyio.run(lambda: _collect_events(session))

        scriber_output = events[-1].content
        self.assertEqual(events[-1].kind, "step_output")
        self.assertIn("No state changes.", scriber_output)
        self.assertLess(
            scriber_output.index("No state changes."),
            scriber_output.index("**Agent:** Scriber"),
        )
        self.assertNotIn("<summary>Round result</summary>", scriber_output)

    def test_continuation_scriber_failure_keeps_state_and_emits_no_summary(self) -> None:
        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                del prompt, kwargs
                return _RunResult(AssemblerContext(done=True))

        class Scriber:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[ScriberPatchList]:
                del prompt, kwargs
                return _RunResult(
                    ScriberPatchList(
                        operations=(
                            SetOperation("/staged", "value"),
                            SetOperation("", "invalid"),
                        )
                    )
                )

        session = _session_with_agents(Assembler(), _ReplyAgent(), Scriber())
        expected_state = {"legacy": "unchanged"}
        session.conversation.state = expected_state
        previous_turn_id = session.conversation.append_user("previous")
        session.conversation.append_assistant(previous_turn_id, "previous reply")
        turn_id = session.conversation.append_user("current")
        session.conversation.append_assistant(turn_id, "current reply")

        events = anyio.run(
            lambda: _collect_events(
                session, continuing=True, continuation_turn_id=turn_id
            )
        )

        event_text = "\n".join(event.content for event in events)
        self.assertEqual(events[-1].kind, "warning")
        self.assertEqual(events[-1].content, "State update failed; the reply was kept.")
        self.assertEqual(session.conversation.state, expected_state)
        self.assertEqual(session.conversation.snapshots[-1].state, expected_state)
        self.assertNotIn("`set` `/staged`", event_text)
        self.assertNotIn("No state changes.", event_text)
        self.assertNotIn("**Agent:** Scriber", event_text)

    def test_model_payloads_refresh_mod_tree_after_assembler_load_and_drop(self) -> None:
        assembler_inputs = []
        chatter_inputs = []
        scriber_inputs = []
        expected_trees = []

        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                assembler_inputs.append(json.loads(prompt))
                deps = kwargs["deps"]
                assert isinstance(deps, ModCatalog)
                match len(assembler_inputs):
                    case 1:
                        expected_trees.append(deps.to_tree())
                        deps.load("Root", path=("Child",))
                        expected_trees.append(deps.to_tree())
                        return _RunResult(AssemblerContext())
                    case 2:
                        deps.drop("Root", path=("Child",))
                        expected_trees.append(deps.to_tree())
                        return _RunResult(AssemblerContext())
                    case 3:
                        return _RunResult(AssemblerContext(done=True))
                    case unreachable:
                        raise AssertionError(f"Unexpected assembler round: {unreachable}")

        class Chatter:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[str]:
                del prompt
                history = kwargs["message_history"]
                assert isinstance(history, Sequence)
                system_request = history[0]
                assert isinstance(system_request, ModelRequest)
                system_prompt = system_request.parts[0]
                assert isinstance(system_prompt, SystemPromptPart)
                chatter_inputs.append(json.loads(system_prompt.content))
                return _RunResult("reply")

        class Scriber:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[ScriberPatchList]:
                assert "deps" not in kwargs
                scriber_inputs.append(json.loads(prompt))
                return _RunResult(ScriberPatchList(operations=()))

        session = _session_with_agents(
            Assembler(),
            Chatter(),
            Scriber(),
            request_limit=3,
        )

        anyio.run(lambda: _collect_events(session))

        self.assertEqual(
            [payload["mods"] for payload in assembler_inputs], expected_trees
        )
        self.assertEqual(chatter_inputs[0]["mods"], expected_trees[-1])
        self.assertEqual(scriber_inputs[0]["mods"], expected_trees[-1])
        self.assertEqual(session._backend_context.catalog.to_tree(), expected_trees[-1])
        self.assertEqual(
            session.conversation.current_mods(),
            (ModReference("Root"),),
        )
        for payload in (
            assembler_inputs[0],
            assembler_inputs[-1],
            chatter_inputs[0],
            scriber_inputs[0],
        ):
            self.assertNotIn("Secret Grandchild", json.dumps(payload["mods"]))
            self.assertNotIn("secret grandchild info", json.dumps(payload["mods"]))

    def test_continuation_scriber_receives_current_mod_tree(self) -> None:
        chatter_inputs = []
        scriber_inputs = []
        expected_trees = []
        test_case = self

        class Assembler:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[AssemblerContext]:
                payload = json.loads(prompt)
                test_case.assertNotIn("Secret Grandchild", json.dumps(payload["mods"]))
                deps = kwargs["deps"]
                assert isinstance(deps, ModCatalog)
                deps.load("Root", path=("Child",))
                expected_trees.append(deps.to_tree())
                return _RunResult(AssemblerContext(done=True))

        class Chatter:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[str]:
                del prompt
                history = kwargs["message_history"]
                assert isinstance(history, Sequence)
                system_request = history[0]
                assert isinstance(system_request, ModelRequest)
                system_prompt = system_request.parts[0]
                assert isinstance(system_prompt, SystemPromptPart)
                chatter_inputs.append(json.loads(system_prompt.content))
                return _RunResult(" continuation")

        class Scriber:
            async def run(
                self, prompt: str, **kwargs: AgentKeyword
            ) -> _RunResult[ScriberPatchList]:
                assert "deps" not in kwargs
                scriber_inputs.append(json.loads(prompt))
                return _RunResult(ScriberPatchList(operations=()))

        session = _session_with_agents(Assembler(), Chatter(), Scriber())
        turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(turn_id, "first reply")
        session.conversation.record_snapshot(turn_id, (ModReference("Root"),))

        anyio.run(
            lambda: _collect_events(
                session, continuing=True, continuation_turn_id=turn_id
            )
        )

        self.assertEqual(chatter_inputs[0]["mods"], expected_trees[0])
        self.assertEqual(scriber_inputs[0]["mods"], expected_trees[0])
        self.assertNotIn(
            "secret grandchild info", json.dumps(scriber_inputs[0]["mods"])
        )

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

    def test_direct_replacement_failure_keeps_staged_branch_and_restores_context(self) -> None:
        class FakeAgent:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AssemblerContext]:
                del prompt
                deps = kwargs["deps"]
                assert isinstance(deps, ModCatalog)
                deps.load("Root", path=("Other",))
                raise ExpectedProviderFailure("assembler failed")

        session = _session_with_agents(FakeAgent(), _ReplyAgent(), _ScriberAgent())
        catalog = session._backend_context.catalog
        catalog.load("Root", path=("Child",))
        turn_id = session.conversation.append_user("old")
        session.conversation.append_assistant(turn_id, "reply")
        session.conversation.record_snapshot(turn_id, (ModReference("Root"),))
        with self.assertRaises(ProviderError):
            anyio.run(
                lambda: _collect_events(session, replacement_turn_id=turn_id)
            )

        replacement = session.conversation.raw_history[0]
        self.assertIsInstance(replacement, UserTurn)
        self.assertEqual(replacement.content, "hello")
        self.assertEqual(session.conversation.snapshots, [])
        self.assertEqual(catalog.loaded_references, (ModReference("Root"),))
        self.assertIs(session._backend_context.catalog, catalog)

    def test_assembler_cancellation_restores_loaded_mod_snapshot(self) -> None:
        started = anyio.Event()
        cancelled = anyio.Event()

        class FakeAgent:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[AssemblerContext]:
                del prompt
                deps = kwargs["deps"]
                assert isinstance(deps, ModCatalog)
                deps.load("Root", path=("Other",))
                started.set()
                await anyio.sleep_forever()
                raise AssertionError("unreachable")

        session = _session_with_agents(FakeAgent(), _ReplyAgent(), _ScriberAgent())
        catalog = session._backend_context.catalog
        catalog.load("Root", path=("Child",))
        turn_id = session.conversation.append_user("old")
        session.conversation.append_assistant(turn_id, "reply")
        prior = catalog.loaded_references
        session.conversation.record_snapshot(turn_id, prior)
        history = session.conversation.raw_history

        async def drive() -> None:
            async def consume() -> None:
                try:
                    await _collect_events(
                        session, continuing=True, continuation_turn_id=turn_id
                    )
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
        self.assertIs(session._backend_context.catalog, catalog)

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
                                {"backend_id": "Root", "path": ["Child"]},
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
        self.assertEqual(session._backend_context.catalog.entries, ())
        self.assertEqual(session._backend_context.catalog.loaded_references, ())

    def test_compaction_restores_mod_references_after_retaining_history(self) -> None:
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
            ),
            catalog=catalog,
        )
        first_turn_id = session.conversation.append_user("first")
        session.conversation.append_assistant(first_turn_id, "first reply")
        session.conversation.record_snapshot(first_turn_id, (ModReference("Root"),))
        second_turn_id = session.conversation.append_user("second")
        session.conversation.append_assistant(second_turn_id, "second reply")
        retained = (ModReference("Root"), ModReference("Root", ("Child",)))
        session.conversation.record_snapshot(second_turn_id, retained)

        result = anyio.run(lambda: session.compact(1))

        self.assertTrue(result.changed)
        self.assertEqual(session.conversation.current_mods(), retained)
        self.assertEqual(catalog.loaded_references, retained)
        self.assertIs(session._backend_context.catalog, catalog)

    def test_compaction_consumes_user_only_attempts_in_contiguous_prefix(self) -> None:
        payloads: list[JsonObject] = []

        class FakeCompactor:
            async def run(self, prompt: str, **kwargs: AgentKeyword) -> _RunResult[str]:
                del kwargs
                payloads.append(json.loads(prompt))
                return _RunResult("summary")

        session = ChatSession(
            "Tester",
            streaming=False,
            runtime=_Runtime(
                backend_agents_enabled=True,
                stage_agents=_StageAgents(compactor=FakeCompactor()),
            ),
        )
        failed = session.conversation.append_user("failed")
        first = session.conversation.append_user("first")
        session.conversation.append_assistant(first, "first reply")
        second = session.conversation.append_user("second")
        session.conversation.append_assistant(second, "second reply")
        session.conversation.state = {"chapter": 2}
        session.conversation.record_snapshot(second)

        result = anyio.run(lambda: session.compact(1))

        self.assertTrue(result.changed)
        self.assertEqual(result.compacted_turn_ids, (failed, first))
        self.assertEqual(
            session.conversation.raw_history,
            (UserTurn(second, "second"), AssistantTurn(second, "second reply")),
        )
        self.assertEqual(session.conversation.state, {"chapter": 2})
        self.assertEqual(
            payloads[0]["turns"],
            [
                {
                    "turn_id": str(failed),
                    "user": {"content": "failed", "attachments": []},
                    "assistant": None,
                },
                {
                    "turn_id": str(first),
                    "user": {"content": "first", "attachments": []},
                    "assistant": {"content": "first reply"},
                },
            ],
        )


async def _collect_events(
    session: ChatSession,
    *,
    continuing: bool = False,
    replacement_turn_id: TurnId | None = None,
    continuation_turn_id: TurnId | None = None,
    staged_turn_id: TurnId | None = None,
) -> list[StreamEvent]:
    return [
        event
        async for event in session.events(
            "hello",
            [],
            continuing=continuing,
            replacement_turn_id=replacement_turn_id,
            continuation_turn_id=continuation_turn_id,
            staged_turn_id=staged_turn_id,
        )
    ]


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
        backend_agents_enabled=True,
        frontend_mod_expansion="",
    )
    return ChatSession("Tester", streaming=False, runtime=runtime, catalog=catalog)


def _catalog() -> ModCatalog:
    return ModCatalog(
        (BackendEntry("Root", "Root", "Root description"),),
        {
            "Root": ModPart(
                name="Root",
                desc="Root description",
                info="root info",
                details=(
                    ModPart(
                        name="Child",
                        desc="Child description",
                        info="child info",
                        details=(
                            ModPart(
                                name="Secret Grandchild",
                                desc="Secret grandchild description",
                                info="secret grandchild info",
                            ),
                        ),
                    ),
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
