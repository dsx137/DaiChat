from __future__ import annotations

import json
from asyncio import current_task
from base64 import b64encode
from copy import deepcopy
from datetime import datetime
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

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
from src.core.agent_trace import format_agent_trace, format_scriber_operations
from src.core.context import parse_preset
from src.core.messages import Attachment, Message, Role
from src.core.turns import TurnId, UserTurn
if TYPE_CHECKING:
    from src.core.turns import ModReference
    from src.infrastructure.mods import ModCatalog
    from src.infrastructure.runtime import TurnRuntime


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
    success_detail: str | None = None


class ProviderError(Exception):
    pass


class SessionClosedError(ProviderError):
    pass


class _CancellableTask(Protocol):
    def cancel(self) -> bool: ...


def error_message(error: BaseException) -> str:
    return str(error).strip() or type(error).__name__


INTERRUPTED = "\n****The conversation is interrupted by the user****"
UNCONFIGURED_RUNTIME_ERROR = "当前平台尚未配置 API Key。"


class ChatSession:
    def __init__(
        self,
        nickname: str,
        streaming: bool,
        *,
        runtime: TurnRuntime | None = None,
        catalog: ModCatalog | None = None,
    ) -> None:
        from src.core.turns import Conversation

        self._default_nickname = nickname
        self.nickname = nickname
        self.streaming = streaming
        self.system = ""
        self.preset: list[Message] = []
        self.user_send = "{prompt}"
        self._scope: anyio.CancelScope | None = None
        self._task: _CancellableTask | None = None
        self._lifecycle_lock = anyio.Lock()
        self.conversation = Conversation()
        self._backend_context = (
            BackendContext() if catalog is None else BackendContext(catalog=catalog)
        )
        self._runtime = runtime
        self._closed = False


    def load_preset(self, text: str) -> None:
        preset = parse_preset(text, self._default_nickname, strip_content=False)
        self.nickname = preset.nickname
        self.system = preset.system
        self.preset = list(preset.messages)
        self.user_send = preset.user_template

    def set_nickname(self, nickname: str) -> None:
        if nickname.strip():
            self.nickname = nickname.strip()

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
        if self._task is not None:
            self._task.cancel()


    @property
    def runtime(self) -> TurnRuntime | None:
        return self._runtime

    async def reconfigure(
        self,
        runtime: TurnRuntime | None,
        catalog: ModCatalog,
        streaming: bool,
        preset: str,
    ) -> None:
        self.cancel()
        async with self._lifecycle_lock:
            if self._closed:
                raise SessionClosedError("Chat session is closed")
            parsed_preset = parse_preset(
                preset, self._default_nickname, strip_content=False
            )
            previous = self._runtime
            if previous is not None:
                await previous.aclose()
            self._runtime = runtime
            self._backend_context.reset(catalog)
            self.streaming = streaming
            self.nickname = parsed_preset.nickname
            self.system = parsed_preset.system
            self.preset = list(parsed_preset.messages)
            self.user_send = parsed_preset.user_template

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
        self._backend_context.restore_catalog(self.conversation.current_mods())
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
        self._backend_context.restore_catalog(self.conversation.current_mods())
        self.conversation.replace_assistant(turn_id, content)
        warning, success_detail = await self._scribe_full_turn(turn_id, content)
        return MutationResult(True, warning, success_detail=success_detail)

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
        boundary_mods = boundary_snapshot.mods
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
        self.conversation.compacted_boundary_mods = boundary_mods
        self.conversation.replace_raw_history(retained_raw_history)
        self.conversation.snapshots = retained_snapshots
        self.conversation.state = deepcopy(boundary_state)
        self._backend_context.sync(self.conversation)
        self._backend_context.restore_catalog(self.conversation.current_mods())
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
        catalog = self._backend_context.catalog
        catalog_snapshot = catalog.loaded_references

        from src.core.context import (
            BackendProjectionContext,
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
        projection_conversation = self.conversation
        if replacement_turn_id is not None:
            projection_conversation = Conversation()
            restore_transaction(projection_conversation, snapshot)
            projection_conversation.truncate_from(replacement_turn_id)
        elif continuation_turn_id is not None:
            projection_conversation = Conversation()
            restore_transaction(projection_conversation, snapshot)
            projection_conversation.truncate_after(continuation_turn_id)
        self._backend_context.restore_catalog(projection_conversation.current_mods())
        backend_context = self._backend_context
        reply = ""
        prose_committed = False
        if task := current_task():
            self._task = task
            try:
                backend_context.sync(
                    projection_conversation,
                    current_user=Message(Role.USER, prompt) if not continuing else None,
                )
                if (
                    runtime.backend_agents_enabled
                    and stages.assembler is not None
                    and catalog.entries
                ):
                    yield StreamEvent.step_start("Assembler")
                    request_limit = stages.assembler_limits.request_limit
                    assembler_rounds = request_limit if request_limit else 1
                    for assembler_round, _ in enumerate(
                        range(assembler_rounds), start=1
                    ):
                        assembler_input = _assembler_input(backend_context)
                        assembled = await stages.assembler.run(
                            assembler_input,
                            deps=catalog,
                            usage_limits=stages.assembler_limits,
                        )
                        assembled_output = assembled.output
                        yield StreamEvent.step_output(
                            format_agent_trace(
                                "Assembler",
                                assembler_input,
                                assembled,
                                round_number=assembler_round,
                            )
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
                        backend_context=BackendProjectionContext(
                            backend_context.catalog.to_tree(),
                            backend_context.state,
                        ),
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
                self._backend_context.sync(
                    self.conversation,
                    current_reply=self.conversation.raw_history[-1].content,
                )
                prose_committed = True
                self.conversation.record_snapshot(
                    turn_id,
                    catalog.loaded_references,
                )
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
                elif runtime.backend_agents_enabled and stages.scriber is not None:
                    try:
                        yield StreamEvent.step_start("Scriber")
                        scriber_input = _scriber_input(self._backend_context)
                        scribed = await stages.scriber.run(
                            scriber_input,
                            usage_limits=stages.scriber_limits,
                        )
                        self.conversation.apply_patch(scribed.output.operations)
                        self._backend_context.sync(
                            self.conversation,
                            current_reply=self.conversation.raw_history[-1].content,
                        )
                        self.conversation.record_snapshot(turn_id)
                        yield StreamEvent.step_output(
                            "\n\n".join(
                                (
                                    format_scriber_operations(scribed.output.operations),
                                    format_agent_trace(
                                        "Scriber",
                                        scriber_input,
                                        scribed,
                                        round_number=1,
                                        include_round_result=False,
                                    ),
                                )
                            )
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
                    self._restore_backend_context(catalog_snapshot)
                elif reply and not prose_committed and continuation_turn_id is None:
                    turn_id = self._commit_reply(
                        prompt,
                        attachments,
                        reply + INTERRUPTED,
                        continuation_turn_id,
                    )
                    self._backend_context.sync(
                        self.conversation,
                        current_reply=reply + INTERRUPTED,
                    )
                    self.conversation.record_snapshot(
                        turn_id,
                        catalog.loaded_references,
                    )
                elif not prose_committed:
                    restore_transaction(self.conversation, snapshot)
                    self._restore_backend_context(catalog_snapshot)
                raise
            except Exception as error:
                if not prose_committed:
                    restore_transaction(self.conversation, snapshot)
                    self._restore_backend_context(catalog_snapshot)
                raise ProviderError(error_message(error)) from error
            finally:
                if self._task is task:
                    self._task = None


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
        if not runtime.backend_agents_enabled or stages.scriber is None:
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
        return None, "\n\n".join(
            (
                format_scriber_operations(scribed.output.operations),
                format_agent_trace(
                    "Scriber", scriber_input, scribed, include_round_result=False
                ),
            )
        )

    def _restore_backend_context(
        self, catalog_references: tuple[ModReference, ...]
    ) -> None:
        from src.core.turns import AssistantTurn, UserTurn

        latest = self.conversation.raw_history[-1] if self.conversation.raw_history else None
        match latest:
            case AssistantTurn(content=content):
                current_reply = content
            case UserTurn() | None:
                current_reply = ""
        self._backend_context.sync(self.conversation, current_reply=current_reply)
        self._backend_context.restore_catalog(catalog_references)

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
            "mods": context.catalog.to_tree(),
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
            "mods": context.catalog.to_tree(),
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
