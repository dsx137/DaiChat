from __future__ import annotations

import json
import re
from base64 import b64encode
from copy import deepcopy
from datetime import datetime
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import anyio
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserContent,
    UserPromptPart,
)

from src.core.backend_context import BackendContext
from src.core.agent_trace import format_agent_trace
from src.core.messages import Attachment, Message, Role
from src.core.turns import TurnId, UserTurn


@dataclass(frozen=True, slots=True)
class StreamEvent:
    kind: Literal["text", "thinking", "notice", "warning", "step_start", "step_output"]
    content: str

    @classmethod
    def text(cls, content: str) -> StreamEvent:
        return cls("text", content)

    @classmethod
    def thinking(cls, content: str) -> StreamEvent:
        return cls("thinking", content)

    @classmethod
    def step_start(cls, name: str) -> StreamEvent:
        return cls("step_start", name)

    @classmethod
    def step_output(cls, content: str) -> StreamEvent:
        return cls("step_output", content)

    @classmethod
    def notice(cls, content: str) -> StreamEvent:
        return cls("notice", content)

    @classmethod
    def warning(cls, content: str) -> StreamEvent:
        return cls("warning", content)


@dataclass(frozen=True, slots=True)
class MutationResult:
    changed: bool
    warning: str | None = None
    compacted_turn_ids: tuple[TurnId, ...] = ()


class ProviderError(Exception):
    pass


class SessionClosedError(ProviderError):
    pass


def error_message(_error: BaseException) -> str:
    return "���Ժ����ԡ�"


_PRESET = re.compile(r"(?m)(^|\n\n)(system|user|user_send|assistant|nickname)\s*:")
INTERRUPTED = "\n****The conversation is interrupted by the user****"
UNCONFIGURED_RUNTIME_ERROR = "��ǰƽ̨��δ���� API Key��"


def _parse_preset(default_nickname: str, text: str) -> tuple[str, str, list[Message], str]:
    nickname = default_nickname
    system = ""
    preset: list[Message] = []
    user_send = "{prompt}"
    sections = list(_PRESET.finditer(text))
    for index, section in enumerate(sections):
        end = sections[index + 1].start() if index + 1 < len(sections) else len(text)
        content = text[section.end() : end].strip()
        match section.group(2):
            case "system":
                system = content
            case "user":
                preset.append(Message(Role.USER, content))
            case "assistant":
                preset.append(Message(Role.ASSISTANT, content))
            case "user_send":
                user_send = content
            case "nickname":
                nickname = content
            case unreachable:
                raise AssertionError(f"Unknown preset section: {unreachable}")
    return nickname, system, preset, user_send


class ChatSession:
    def __setattr__(self, name: str, value: Any) -> None:
        if name == "history":
            raise AttributeError("ChatSession history is owned by Conversation")
        super().__setattr__(name, value)

    def __init__(
        self,
        nickname: str,
        streaming: bool,
        *,
        runtime: Any | None = None,
    ) -> None:
        from src.core.turns import Conversation

        self._default_nickname = nickname
        self.nickname = nickname
        self.streaming = streaming
        self.system = ""
        self.preset: list[Message] = []
        self.user_send = "{prompt}"
        self._scope: anyio.CancelScope | None = None
        self._lifecycle_lock = anyio.Lock()
        self.conversation = Conversation()
        self._backend_context = BackendContext()
        self._runtime = runtime
        self._closed = False


    def load_preset(self, text: str) -> None:
        nickname, system, preset, user_send = _parse_preset(self._default_nickname, text)
        self.nickname = nickname
        self.system = system
        self.preset = preset
        self.user_send = user_send

    def set_nickname(self, nickname: str) -> None:
        if nickname.strip():
            self.nickname = nickname.strip()

    def change_nickname(self, nickname: str) -> str:
        self.nickname = nickname
        return self.nickname

    def disable_model_prefix(self) -> None:
        for message in self.preset:
            if message.role is Role.ASSISTANT:
                message.content = "get"

    def debug_history(self) -> str:
        history = "\n".join(
            f"{message.role.value}: {message.content}"
            for message in self.conversation.messages()
        )
        return f"=== CURRENT HISTORY ===\n{history}\n=== END HISTORY ==="


    def cancel(self) -> None:
        if self._scope is not None:
            self._scope.cancel()


    @property
    def runtime(self) -> Any | None:
        return self._runtime

    async def reconfigure(
        self, runtime, streaming: bool, preset: str
    ) -> None:
        self.cancel()
        async with self._lifecycle_lock:
            if self._closed:
                raise SessionClosedError("Chat session is closed")
            nickname, system, preset_messages, user_send = _parse_preset(
                self._default_nickname, preset
            )
            previous = self._runtime
            if previous is not None:
                await previous.aclose()
            self._runtime = runtime
            self._backend_context.reset()
            self.streaming = streaming
            self.nickname = nickname
            self.system = system
            self.preset = preset_messages
            self.user_send = user_send

    async def clear_history(self) -> None:
        async with self._lifecycle_lock:
            self.conversation.clear()
            self._backend_context.reset()

    async def go_back(self) -> bool:
        async with self._lifecycle_lock:
            return self._go_back()

    def _go_back(self) -> bool:
        if not self.conversation.raw_history:
            return False
        from src.core.turns import AssistantTurn, UserTurn

        records = self.conversation.raw_history
        if not records:
            return False
        match records[-1]:
            case AssistantTurn():
                boundary = records[:-1]
            case UserTurn():
                boundary = records
        target: TurnId | None = None
        for record in reversed(boundary):
            match record:
                case AssistantTurn(turn_id=turn_id):
                    target = turn_id
                    break
                case UserTurn():
                    continue
        if target is None:
            self.conversation.truncate_from(records[0].turn_id)
        else:
            self.conversation.truncate_after(target)
        self._backend_context.reset()
        self._backend_context.replace_facts(self.conversation.current_facts())
        return True

    async def replace_reply(self, content: str) -> MutationResult:
        async with self._lifecycle_lock:
            return await self._replace_reply(content)

    async def _replace_reply(self, content: str) -> MutationResult:
        from src.core.turns import AssistantTurn

        if not content.strip():
            return MutationResult(False)
        latest = self.conversation.raw_history[-1] if self.conversation.raw_history else None
        match latest:
            case AssistantTurn(turn_id=turn_id):
                user_turn = self.replacement_user_turn(turn_id)
            case _:
                return MutationResult(False)
        if user_turn is None:
            return MutationResult(False)
        self._backend_context.reset()
        self._backend_context.replace_facts(self.conversation.current_facts())
        self.conversation.replace_assistant(turn_id, content)
        warning, _ = await self._scribe_full_turn(turn_id, content)
        return MutationResult(True, warning)

    async def compact(self, retention: int) -> MutationResult:
        async with self._lifecycle_lock:
            return await self._compact(retention)

    async def _compact(self, retention: int) -> MutationResult:
        from src.core.turns import ContractError, Summary

        if retention < 1:
            return MutationResult(False)
        try:
            complete_turns = self.conversation.validated_complete_turns()
        except ContractError:
            raise ProviderError("History compaction failed.") from None
        eligible = complete_turns[:-retention]
        if not eligible:
            return MutationResult(False)
        runtime = self._runtime
        if runtime is None:
            raise ProviderError("Stage runtime is not configured")
        if not runtime.backend_agents_enabled or runtime.stage_agents.compactor is None:
            return MutationResult(False, "History compaction requires backend agents.")
        stages = runtime.stage_agents
        prior_summary = self.conversation.summary
        compacted_turn_ids = tuple(user_turn.turn_id for user_turn, _ in eligible)
        boundary_turn_id = eligible[-1][1].turn_id
        boundary_snapshot = next(
            snapshot
            for snapshot in self.conversation.snapshots
            if snapshot.turn_id == boundary_turn_id
        )
        retained_raw_history = [
            record
            for record in self.conversation.raw_history
            if record.turn_id not in compacted_turn_ids
        ]
        retained_snapshot_ids = {
            assistant_turn.turn_id
            for _, assistant_turn in complete_turns[len(eligible) :]
        }
        retained_snapshots = [
            snapshot
            for snapshot in self.conversation.snapshots
            if snapshot.turn_id in retained_snapshot_ids
        ]
        boundary_state = deepcopy(boundary_snapshot.state)
        boundary_facts = boundary_snapshot.facts
        payload = json.dumps(
            {
                "summary": prior_summary.content if prior_summary is not None else None,
                "turns": [
                    {
                        "turn_id": str(user_turn.turn_id),
                        "user": {
                            "content": user_turn.content,
                            "attachments": [
                                {
                                    "data_base64": b64encode(attachment.data).decode("ascii"),
                                    "filename": attachment.filename,
                                    "mime_type": attachment.mime_type,
                                }
                                for attachment in user_turn.attachments
                            ],
                        },
                        "assistant": {"content": assistant_turn.content},
                    }
                    for user_turn, assistant_turn in eligible
                ],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        with anyio.CancelScope() as scope:
            self._scope = scope
            try:
                compacted = await stages.compactor.run(
                    payload, usage_limits=stages.compactor_limits
                )
            finally:
                self._scope = None
        if scope.cancel_called or scope.cancelled_caught:
            raise anyio.get_cancelled_exc_class()
        summary = compacted.output.strip()
        if not summary:
            return MutationResult(False, "History compaction failed; no changes were made.")
        if scope.cancel_called or scope.cancelled_caught:
            raise anyio.get_cancelled_exc_class()
        self.conversation.summary = Summary(summary)
        self.conversation.compacted_boundary_state = boundary_state
        self.conversation.compacted_boundary_facts = boundary_facts
        self.conversation.replace_raw_history(retained_raw_history)
        self.conversation.snapshots = retained_snapshots
        self.conversation.state = deepcopy(boundary_state)
        self._backend_context.sync(self.conversation)
        self._backend_context.replace_facts(self.conversation.current_facts())
        return MutationResult(True, compacted_turn_ids=compacted_turn_ids)

    def replacement_user_turn(self, turn_id: TurnId) -> UserTurn | None:
        from src.core.turns import AssistantTurn, UserTurn

        for index, record in enumerate(self.conversation.raw_history):
            if not isinstance(record, UserTurn) or record.turn_id != turn_id:
                continue
            following = (
                self.conversation.raw_history[index + 1]
                if index + 1 < len(self.conversation.raw_history)
                else None
            )
            if isinstance(following, AssistantTurn) and following.turn_id == turn_id:
                return record
            return None
        return None

    def latest_assistant_turn_id(self) -> TurnId | None:
        from src.core.turns import AssistantTurn

        latest = self.conversation.raw_history[-1] if self.conversation.raw_history else None
        return latest.turn_id if isinstance(latest, AssistantTurn) else None

    def latest_user_turn_id(self) -> TurnId | None:
        from src.core.turns import UserTurn

        latest = self.conversation.raw_history[-1] if self.conversation.raw_history else None
        return latest.turn_id if isinstance(latest, UserTurn) else None


    async def aclose(self) -> None:
        self.cancel()
        async with self._lifecycle_lock:
            if self._closed:
                return
            runtime = self._runtime
            if runtime is not None:
                await runtime.aclose()
            self._runtime = None
            self._closed = True


    async def events(
        self,
        prompt: str,
        attachments: list[Attachment],
        continuing: bool = False,
        replacement_turn_id: TurnId | None = None,
        continuation_turn_id: TurnId | None = None,
    ) -> AsyncIterator[StreamEvent]:
        async with self._lifecycle_lock:
            async for event in self._events(
                prompt,
                attachments,
                continuing,
                replacement_turn_id,
                continuation_turn_id,
            ):
                yield event

    async def _events(
        self,
        prompt: str,
        attachments: list[Attachment],
        continuing: bool = False,
        replacement_turn_id: TurnId | None = None,
        continuation_turn_id: TurnId | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if self._closed:
            raise SessionClosedError("Chat session is closed")
        runtime = self._runtime
        if runtime is None:
            raise ProviderError(UNCONFIGURED_RUNTIME_ERROR)
        stages = runtime.stage_agents
        catalog = runtime.backend_catalog

        from src.core.context import (
            AssemblerStateContext,
            CurrentUserInput,
            ProjectionInput,
            project_prompt,
            restore_transaction,
            snapshot_transaction,
        )
        from src.core.turns import AssistantTurn, Conversation
        if replacement_turn_id is not None and (
            continuing or continuation_turn_id is not None
        ):
            raise ProviderError("Conversation cannot replace and continue simultaneously")
        if continuation_turn_id is not None and not continuing:
            raise ProviderError("Conversation continuation requires continuation mode")
        if replacement_turn_id is not None and self.replacement_user_turn(replacement_turn_id) is None:
            raise ProviderError("Conversation branch is no longer active")
        continuation_user = None
        if continuing:
            continuation_turn_id = continuation_turn_id or self.latest_assistant_turn_id()
            if continuation_turn_id is None:
                raise ProviderError("Conversation cannot continue without an assistant turn")
            continuation_user = self.replacement_user_turn(continuation_turn_id)
            if continuation_user is None:
                raise ProviderError("Conversation cannot continue without an assistant turn")
        snapshot = snapshot_transaction(self.conversation)
        backend_context_snapshot = deepcopy(self._backend_context)
        backend_context = deepcopy(self._backend_context)
        projection_conversation = self.conversation
        if replacement_turn_id is not None:
            self._backend_context.reset()
            projection_conversation = Conversation()
            restore_transaction(projection_conversation, snapshot)
            projection_conversation.truncate_from(replacement_turn_id)
        elif continuation_turn_id is not None:
            self._backend_context.reset()
            projection_conversation = Conversation()
            restore_transaction(projection_conversation, snapshot)
            projection_conversation.truncate_after(continuation_turn_id)
        if projection_conversation is not self.conversation:
            backend_context.replace_facts(projection_conversation.current_facts())
        reply = ""
        prose_committed = False
        with anyio.CancelScope() as scope:
            self._scope = scope
            try:
                backend_context.sync(
                    projection_conversation,
                    current_user=Message(Role.USER, prompt) if not continuing else None,
                )
                assembler_context = AssemblerStateContext(
                    backend_context.retrieved_facts
                )
                if (
                    runtime.backend_agents_enabled
                    and catalog is not None
                    and stages.assembler is not None
                    and catalog.entries
                ):
                    yield StreamEvent.step_start("Assembler")
                    request_limit = getattr(stages.assembler_limits, "request_limit", None)
                    assembler_rounds = request_limit if request_limit else 1
                    for _ in range(assembler_rounds):
                        assembler_input = _assembler_input(backend_context)
                        assembled = await stages.assembler.run(
                            assembler_input,
                            deps=catalog,
                            usage_limits=stages.assembler_limits,
                        )
                        assembled_output = assembled.output
                        if assembled_output.facts is not None:
                            backend_context.replace_facts(assembled_output.facts)
                        backend_context.apply_fact_changes(
                            assembled_output.add,
                            assembled_output.update,
                            assembled_output.delete,
                        )
                        assembler_context = AssemblerStateContext(
                            backend_context.retrieved_facts
                        )
                        yield StreamEvent.step_output(
                            format_agent_trace("Assembler", assembler_input, assembled)
                        )
                        if assembled_output.done:
                            break
                projection = project_prompt(
                    ProjectionInput(
                        conversation=projection_conversation,
                        preset=self._projection_preset(),
                        default_nickname=self._default_nickname,
                        current_user=CurrentUserInput(prompt, tuple(attachments)),
                        frontend_mod_expansion=runtime.frontend_mod_expansion,
                        assembler_context=assembler_context,
                        timestamp=datetime.now(),
                    )
                )
                history = _model_history(projection.messages[:-1])
                if self.streaming:
                    async with stages.chatter.run_stream(
                        _user_content(projection.current),
                        message_history=history,
                        usage_limits=stages.chatter_limits,
                    ) as streamed:
                        async for content in streamed.stream_text(delta=True):
                            reply += content
                            yield StreamEvent.text(content)
                else:
                    chatted = await stages.chatter.run(
                        _user_content(projection.current),
                        message_history=history,
                        usage_limits=stages.chatter_limits,
                    )
                    reply = chatted.output
                    if reply:
                        yield StreamEvent.text(reply)
                turn_id = self._commit_reply(
                    prompt, attachments, reply, continuation_turn_id, replacement_turn_id
                )
                self._backend_context = backend_context
                self._backend_context.sync(
                    self.conversation,
                    current_reply=self.conversation.raw_history[-1].content,
                )
                prose_committed = True
                self.conversation.record_snapshot(turn_id, self._backend_context.retrieved_facts)
                if continuation_user is not None and runtime.backend_agents_enabled:
                    yield StreamEvent.step_start("Scriber")
                    assistant = self.conversation.raw_history[-1]
                    match assistant:
                        case AssistantTurn(content=content):
                            warning, trace = await self._scribe_full_turn(
                                turn_id, content
                            )
                        case unreachable:
                            raise AssertionError(f"Expected assistant turn, got {unreachable}")
                    yield StreamEvent.step_output(trace or warning or "Scriber completed")
                    if warning is not None:
                        yield StreamEvent.warning(warning)
                elif (
                    runtime.backend_agents_enabled
                    and catalog is not None
                ):
                    try:
                        yield StreamEvent.step_start("Scriber")
                        scriber_input = _scriber_input(self._backend_context)
                        scribed = await stages.scriber.run(
                            scriber_input,
                            deps=catalog,
                            usage_limits=stages.scriber_limits,
                        )
                        self.conversation.apply_patch(scribed.output.operations)
                        self._backend_context.sync(
                            self.conversation,
                            current_reply=self.conversation.raw_history[-1].content,
                        )
                        self.conversation.record_snapshot(turn_id)
                        yield StreamEvent.step_output(
                            format_agent_trace("Scriber", scriber_input, scribed)
                        )
                    except (GeneratorExit, anyio.get_cancelled_exc_class()):
                        raise
                    except Exception:
                        yield StreamEvent.warning("State update failed; the reply was kept.")
                else:
                    self.conversation.record_snapshot(turn_id)
            except (GeneratorExit, anyio.get_cancelled_exc_class()):
                if replacement_turn_id is not None:
                    restore_transaction(self.conversation, snapshot)
                    self._backend_context = backend_context_snapshot
                elif reply and not prose_committed and continuation_turn_id is None:
                    self._commit_reply(
                        prompt,
                        attachments,
                        reply + INTERRUPTED,
                        continuation_turn_id,
                    )
                    self._backend_context.sync(
                        self.conversation,
                        current_reply=reply + INTERRUPTED,
                    )
                elif not prose_committed:
                    restore_transaction(self.conversation, snapshot)
                    self._backend_context = backend_context_snapshot
                raise
            except Exception as error:
                if not prose_committed:
                    restore_transaction(self.conversation, snapshot)
                    self._backend_context = backend_context_snapshot
                raise ProviderError(error_message(error)) from error
            finally:
                if self._scope is scope:
                    self._scope = None


    def _commit_reply(
        self,
        prompt: str,
        attachments: list[Attachment],
        reply: str,
        continuation_turn_id: TurnId | None,
        replacement_turn_id: TurnId | None = None,
    ) -> TurnId:
        if replacement_turn_id is not None:
            self.conversation.truncate_from(replacement_turn_id)
            turn_id = self.conversation.append_user(prompt, attachments)
            self.conversation.append_assistant(turn_id, reply)
            return turn_id
        if continuation_turn_id is not None:
            self.conversation.truncate_after(continuation_turn_id)
            self.conversation.append_to_assistant(continuation_turn_id, reply)
            return continuation_turn_id
        turn_id = self.conversation.append_user(prompt, attachments)
        self.conversation.append_assistant(turn_id, reply)
        return turn_id

    async def _scribe_full_turn(
        self, turn_id: TurnId, assistant_content: str
    ) -> tuple[str | None, str | None]:
        from src.core.turns import apply_patch

        runtime = self._runtime
        if runtime is None:
            self._backend_context.sync(self.conversation, current_reply=assistant_content)
            self.conversation.record_snapshot(turn_id)
            return "State update failed; the reply was kept.", None
        stages = runtime.stage_agents
        catalog = runtime.backend_catalog
        if not runtime.backend_agents_enabled or stages.scriber is None or catalog is None:
            self._backend_context.sync(self.conversation, current_reply=assistant_content)
            self.conversation.record_snapshot(turn_id)
            return None, None
        state_before_turn = self.conversation.state_before(turn_id)
        self._backend_context.sync(
            self.conversation,
            current_reply=assistant_content,
            state=state_before_turn,
        )
        scriber_input = _scriber_input(self._backend_context)
        try:
            scribed = await stages.scriber.run(
                scriber_input,
                deps=catalog,
                usage_limits=stages.scriber_limits,
            )
            updated_state = apply_patch(state_before_turn, scribed.output.operations)
        except (GeneratorExit, anyio.get_cancelled_exc_class()):
            self._backend_context.sync(self.conversation, current_reply=assistant_content)
            self.conversation.record_snapshot(turn_id)
            raise
        except Exception:
            self._backend_context.sync(self.conversation, current_reply=assistant_content)
            self.conversation.record_snapshot(turn_id)
            return "State update failed; the reply was kept.", None
        self.conversation.state = updated_state
        self._backend_context.sync(self.conversation, current_reply=assistant_content)
        self.conversation.record_snapshot(turn_id)
        return None, format_agent_trace("Scriber", scriber_input, scribed)

    def _projection_preset(self) -> str:
        sections: list[str] = []
        if self.system:
            sections.append(f"system:\n{self.system}")
        for message in self.preset:
            match message.role:
                case Role.USER:
                    sections.append(f"user:\n{message.content}")
                case Role.ASSISTANT:
                    sections.append(f"assistant:\n{message.content}")
                case Role.SYSTEM:
                    sections.append(f"system:\n{message.content}")
        if self.user_send != "{prompt}":
            sections.append(f"user_send:\n{self.user_send}")
        if self.nickname != self._default_nickname:
            sections.append(f"nickname:\n{self.nickname}")
        return "\n\n".join(sections)


def _assembler_input(context: BackendContext) -> str:
    return json.dumps(
        {
            "conversation_history": context.conversation_history,
            "retrieved_facts": context.retrieved_facts,
            "state": context.state,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _scriber_input(context: BackendContext) -> str:
    return json.dumps(
        {
            "conversation_history": context.conversation_history,
            "current_reply": context.current_reply,
            "retrieved_facts": context.retrieved_facts,
            "state": context.state,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _user_content(message: Message) -> str | list[UserContent]:
    if not message.attachments:
        return message.content
    return [
        message.content,
        *[
            BinaryContent(attachment.data, media_type=attachment.mime_type)
            for attachment in message.attachments
        ],
    ]


def _model_history(messages: Sequence[Message]) -> list[ModelMessage]:
    history: list[ModelMessage] = []
    for message in messages:
        match message.role:
            case Role.SYSTEM:
                history.append(ModelRequest(parts=[SystemPromptPart(message.content)]))
            case Role.USER:
                history.append(ModelRequest(parts=[UserPromptPart(_user_content(message))]))
            case Role.ASSISTANT:
                history.append(ModelResponse(parts=[TextPart(message.content)]))
    return history
