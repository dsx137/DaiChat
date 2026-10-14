from __future__ import annotations

from asyncio import current_task
from datetime import datetime
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, assert_never

import anyio
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    UserContent,
    UserPromptPart,
)

from src.core.context import parse_preset
from src.core.messages import Attachment, Message, Role
from src.core.turns import TurnId, UserTurn
if TYPE_CHECKING:
    from src.infrastructure.runtime import TurnRuntime


@dataclass(frozen=True, slots=True)
class StreamEvent:
    kind: Literal["text", "thinking", "notice", "warning"]
    content: str

    @classmethod
    def text(cls, content: str) -> StreamEvent:
        return cls("text", content)

    @classmethod
    def thinking(cls, content: str) -> StreamEvent:
        return cls("thinking", content)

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
    success_detail: str | None = None


class ProviderError(Exception):
    pass


class SessionClosedError(ProviderError):
    pass


class _CancellableTask(Protocol):
    def cancel(self) -> bool: ...


def error_message(error: BaseException) -> str:
    """Summarize at most 32 exceptions with three messages and six group leaves."""
    messages: list[str] = []
    details: list[str] = []
    seen = {id(error)}
    pending: list[tuple[BaseException, bool]] = [(error, False)]
    truncated = False
    for current, in_group in pending:
        chain = current.__cause__ or current.__context__
        children: tuple[BaseException, ...] = ()
        message = str(current).strip() or type(current).__name__
        match current:
            case BaseExceptionGroup(exceptions=exceptions):
                children = exceptions[:32]
                truncated |= len(exceptions) > 32
            case OSError():
                codes = ", ".join(
                    f"{name}={value}" for name in ("errno", "winerror")
                    if (value := getattr(current, name, None)) is not None
                )
                label = type(current).__name__ + (f" ({codes})" if codes else "")
                message = f"{label}: {message}"
            case BaseException():
                pass
            case unreachable:
                assert_never(unreachable)
        message = " ".join("".join(
            character if character.isprintable() else " " for character in message
        ).split()) or type(current).__name__
        if len(message) > 240:
            message = message[:237] + "..."
            truncated = True
        leaf = in_group and not children and (chain is None or id(chain) in seen)
        target, limit = (details, 6) if leaf else (messages, 3)
        if message not in messages and message not in details:
            if len(target) < limit:
                target.append(message)
            elif leaf:
                truncated = True
        following = ((chain,) if chain is not None else ()) + children
        for child in following:
            if id(child) in seen:
                continue
            if len(seen) == 32:
                truncated = True
                break
            seen.add(id(child))
            pending.append((child, in_group or bool(children)))
    if truncated:
        details.append("[diagnostics truncated]")
    return " -> ".join(messages + details)


INTERRUPTED = "\n****The conversation is interrupted by the user****"
UNCONFIGURED_RUNTIME_ERROR = "当前平台尚未配置 API Key。"


class ChatSession:
    def __init__(
        self,
        nickname: str,
        streaming: bool,
        *,
        runtime: TurnRuntime | None = None,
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
            self.streaming = streaming
            self.nickname = parsed_preset.nickname
            self.system = parsed_preset.system
            self.preset = list(parsed_preset.messages)
            self.user_send = parsed_preset.user_template

    async def clear_history(self) -> None:
        async with self._lifecycle_lock:
            self.conversation.clear()

    async def go_back(self) -> bool:
        async with self._lifecycle_lock:
            return self._go_back()

    def _go_back(self) -> bool:
        if not self.conversation.raw_history:
            return False
        from src.core.turns import AssistantTurn, UserTurn

        records = self.conversation.raw_history
        for record in reversed(records):
            match record:
                case UserTurn(turn_id=turn_id):
                    self.conversation.truncate_from(turn_id)
                    break
                case AssistantTurn():
                    continue
                case unreachable:
                    assert_never(unreachable)
        return True

    async def replace_reply(self, content: str) -> MutationResult:
        async with self._lifecycle_lock:
            return await self._replace_reply(content)

    async def _replace_reply(self, content: str) -> MutationResult:
        from src.core.turns import AssistantTurn, UserTurn

        if not content.strip():
            return MutationResult(False)
        latest = self.conversation.raw_history[-1] if self.conversation.raw_history else None
        match latest:
            case AssistantTurn(turn_id=turn_id):
                user_turn = self.replacement_user_turn(turn_id)
            case UserTurn(turn_id=turn_id) as user_turn:
                pass
            case None:
                return MutationResult(False)
            case unreachable:
                assert_never(unreachable)
        if user_turn is None:
            return MutationResult(False)
        match latest:
            case AssistantTurn():
                self.conversation.replace_assistant(turn_id, content)
            case UserTurn():
                self.conversation.append_assistant(turn_id, content)
            case None:
                raise AssertionError("latest turn disappeared")
            case unreachable:
                assert_never(unreachable)
        return MutationResult(True)

    async def stage_user_request(
        self,
        prompt: str,
        attachments: Sequence[Attachment],
        replacement_turn_id: TurnId | None = None,
    ) -> TurnId:
        async with self._lifecycle_lock:
            return self._stage_user_request(prompt, attachments, replacement_turn_id)

    def _stage_user_request(
        self,
        prompt: str,
        attachments: Sequence[Attachment],
        replacement_turn_id: TurnId | None = None,
    ) -> TurnId:
        if self._closed:
            raise SessionClosedError("Chat session is closed")
        if replacement_turn_id is not None:
            if self.replacement_user_turn(replacement_turn_id) is None:
                raise ProviderError("Conversation branch is no longer active")
            self.conversation.truncate_from(replacement_turn_id)
        turn_id = self.conversation.append_user(prompt, attachments)
        return turn_id

    def replacement_user_turn(self, turn_id: TurnId) -> UserTurn | None:
        from src.core.turns import UserTurn

        for record in self.conversation.raw_history:
            if isinstance(record, UserTurn) and record.turn_id == turn_id:
                return record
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
        staged_turn_id: TurnId | None = None,
    ) -> AsyncIterator[StreamEvent]:
        async with self._lifecycle_lock:
            async for event in self._events(
                prompt,
                attachments,
                continuing,
                replacement_turn_id,
                continuation_turn_id,
                staged_turn_id,
            ):
                yield event

    async def _events(
        self,
        prompt: str,
        attachments: list[Attachment],
        continuing: bool = False,
        replacement_turn_id: TurnId | None = None,
        continuation_turn_id: TurnId | None = None,
        staged_turn_id: TurnId | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if self._closed:
            raise SessionClosedError("Chat session is closed")
        runtime = self._runtime
        if runtime is None:
            raise ProviderError(UNCONFIGURED_RUNTIME_ERROR)
        stages = runtime.stage_agents

        from src.core.context import (
            CurrentUserInput,
            ProjectionInput,
            project_prompt,
            restore_transaction,
            snapshot_transaction,
        )
        from src.core.turns import AssistantTurn, Conversation, UserTurn
        if staged_turn_id is not None and (
            continuing or continuation_turn_id is not None or replacement_turn_id is not None
        ):
            raise ProviderError("Staged requests cannot replace or continue")
        if replacement_turn_id is not None and continuing:
            raise ProviderError("Conversation cannot replace and continue simultaneously")
        if continuation_turn_id is not None and not continuing:
            raise ProviderError("Conversation continuation requires continuation mode")
        continuation_user = None
        if continuing:
            continuation_turn_id = continuation_turn_id or self.latest_assistant_turn_id()
            if continuation_turn_id is None:
                raise ProviderError("Conversation cannot continue without an assistant turn")
            continuation_user = self.replacement_user_turn(continuation_turn_id)
            if continuation_user is None:
                raise ProviderError("Conversation cannot continue without an assistant turn")
        else:
            staged_turn_id = staged_turn_id or self._stage_user_request(
                prompt, attachments, replacement_turn_id
            )
            latest = self.conversation.raw_history[-1]
            match latest:
                case UserTurn(turn_id=turn_id) as staged_user if turn_id == staged_turn_id:
                    prompt = staged_user.content
                    attachments = list(staged_user.attachments)
                case UserTurn() | AssistantTurn():
                    raise ProviderError("Staged request is no longer active")
                case unreachable:
                    assert_never(unreachable)
        snapshot = snapshot_transaction(self.conversation)
        projection_conversation = self.conversation
        if staged_turn_id is not None:
            projection_conversation = Conversation()
            restore_transaction(projection_conversation, snapshot)
            projection_conversation.truncate_from(staged_turn_id)
        elif continuation_turn_id is not None:
            projection_conversation = Conversation()
            restore_transaction(projection_conversation, snapshot)
            projection_conversation.truncate_after(continuation_turn_id)
        reply = ""
        prose_committed = False
        if task := current_task():
            self._task = task
            try:
                projection = project_prompt(
                    ProjectionInput(
                        conversation=projection_conversation,
                        preset=self._projection_preset(),
                        default_nickname=self._default_nickname,
                        current_user=CurrentUserInput(prompt, tuple(attachments)),
                        timestamp=datetime.now(),
                        frontend_mod_expansion=runtime.frontend_mod_expansion,
                    )
                )
                history = _model_history(projection.messages[:-1])
                if self.streaming:
                    async with stages.chatter.run_stream_events(
                        _user_content(projection.current),
                        message_history=history,
                        usage_limits=stages.chatter_limits,
                    ) as events:
                        async for event in events:
                            match event:  # noqa: MATCH_OK - lifecycle events carry no content
                                case (
                                    PartStartEvent(part=ThinkingPart(content=content))
                                    | PartDeltaEvent(
                                        delta=ThinkingPartDelta(content_delta=content)
                                    )
                                ) if content:
                                    yield StreamEvent.thinking(content)
                                case (
                                    PartStartEvent(part=TextPart(content=content))
                                    | PartDeltaEvent(
                                        delta=TextPartDelta(content_delta=content)
                                    )
                                ) if content:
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
                if not reply.strip():
                    raise ProviderError("Empty response from chat")
                self._commit_reply(reply, staged_turn_id, continuation_turn_id)
                prose_committed = True
            except (GeneratorExit, anyio.get_cancelled_exc_class()):
                if reply and not prose_committed:
                    self._commit_reply(
                        reply + INTERRUPTED, staged_turn_id, continuation_turn_id
                    )
                elif not prose_committed:
                    restore_transaction(self.conversation, snapshot)
                raise
            except Exception as error:
                if not prose_committed:
                    restore_transaction(self.conversation, snapshot)
                raise ProviderError(str(error).strip() or type(error).__name__) from error
            finally:
                if self._task is task:
                    self._task = None


    def _commit_reply(
        self,
        reply: str,
        staged_turn_id: TurnId | None,
        continuation_turn_id: TurnId | None,
    ) -> TurnId:
        if continuation_turn_id is not None:
            self.conversation.truncate_after(continuation_turn_id)
            self.conversation.append_to_assistant(continuation_turn_id, reply)
            return continuation_turn_id
        if staged_turn_id is None:
            raise ProviderError("Generation requires a staged user request")
        self.conversation.append_assistant(staged_turn_id, reply)
        return staged_turn_id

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
