from __future__ import annotations

from asyncio import current_task
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Literal, Protocol, assert_never, runtime_checkable
from weakref import ReferenceType, WeakKeyDictionary, ref

import anyio
from chainlit.logger import logger

from src.core.chat import (
    Attachment,
    ChatSession,
    ProviderError,
    StreamEvent,
    error_message,
)
from src.core.turns import TurnId


GenerationStatus = Literal["running", "succeeded", "failed", "cancelled"]


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    prompt: str
    attachments: tuple[Attachment, ...]
    continuing: bool
    replacement_turn_id: TurnId | None = None
    continuation_turn_id: TurnId | None = None
    staged_turn_id: TurnId | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    status: GenerationStatus
    error: ProviderError | None = None


class _ProviderSession(Protocol):
    def events(
        self,
        prompt: str,
        attachments: list[Attachment],
        continuing: bool = False,
        replacement_turn_id: TurnId | None = None,
        continuation_turn_id: TurnId | None = None,
        staged_turn_id: TurnId | None = None,
    ) -> AsyncIterator[StreamEvent]: ...


@runtime_checkable
class _ClosableEventStream(Protocol):
    def __aiter__(self) -> AsyncIterator[StreamEvent]: ...

    async def __anext__(self) -> StreamEvent: ...

    async def aclose(self) -> None: ...


class _CancellableTask(Protocol):
    def cancel(self) -> bool: ...


class GenerationJob:
    """Own provider execution independently from a transient renderer."""

    def __init__(self, session: _ProviderSession, request: GenerationRequest) -> None:
        self._session: _ProviderSession | None = session
        self._request = request
        self._events: list[StreamEvent] = []
        self._condition = anyio.Condition()
        self._result: GenerationResult | None = None
        self._task: _CancellableTask | None = None
        self._started = False
        self._cancel_requested = False
        self._subscribers = 0
        self._on_closed: Callable[[], None] | None = None

    @property
    def result(self) -> GenerationResult | None:
        return self._result

    @property
    def running(self) -> bool:
        return self._result is None

    def start(self) -> None:
        task = current_task()
        assert task is not None
        self._task = task.get_loop().create_task(self._produce())

    def cancel(self) -> None:
        if self._result is not None:
            return
        if self._cancel_requested:
            return
        self._cancel_requested = True
        if self._started and self._task is not None:
            self._task.cancel()

    def on_closed(self, callback: Callable[[], None]) -> None:
        self._on_closed = callback

    async def wait(self) -> GenerationResult:
        async with self._condition:
            while self._result is None:
                await self._condition.wait()
            return self._result

    async def subscribe(self) -> AsyncIterator[StreamEvent]:
        self._subscribers += 1
        index = 0
        try:
            while True:
                async with self._condition:
                    while index == len(self._events) and self._result is None:
                        await self._condition.wait()
                    if index < len(self._events):
                        event = self._events[index]
                        index += 1
                    else:
                        result = self._result
                        assert result is not None
                        match result.status:
                            case "running":
                                raise AssertionError("running job has no pending events")
                            case "succeeded" | "cancelled":
                                return
                            case "failed":
                                error = result.error
                                assert error is not None
                                raise error
                            case unreachable:
                                assert_never(unreachable)
                yield event
        finally:
            self._subscribers -= 1
            self._close_if_ready()

    async def _produce(self) -> None:
        self._started = True
        if self._cancel_requested:
            await self._finish(GenerationResult("cancelled"))
            return
        request = self._request
        try:
            session = self._session
            assert session is not None
            if request.staged_turn_id is None:
                stream = session.events(
                    request.prompt,
                    list(request.attachments),
                    request.continuing,
                    replacement_turn_id=request.replacement_turn_id,
                    continuation_turn_id=request.continuation_turn_id,
                )
            else:
                stream = session.events(
                    request.prompt,
                    list(request.attachments),
                    request.continuing,
                    continuation_turn_id=request.continuation_turn_id,
                    staged_turn_id=request.staged_turn_id,
                )
            if not isinstance(stream, _ClosableEventStream):
                raise TypeError("Provider event stream must support explicit closure")
            try:
                async for event in stream:
                    async with self._condition:
                        self._events.append(event)
                        self._condition.notify_all()
            finally:
                await stream.aclose()
        except ProviderError as error:
            logger.exception("Model generation failed: %s", error_message(error))
            await self._finish(GenerationResult("failed", error))
        except anyio.get_cancelled_exc_class():
            await self._finish(GenerationResult("cancelled"))
        except Exception as error:
            logger.exception("Model generation failed: %s", error_message(error))
            provider_error = ProviderError(str(error).strip() or type(error).__name__)
            provider_error.__cause__ = error
            await self._finish(GenerationResult("failed", provider_error))
        else:
            await self._finish(GenerationResult("succeeded"))

    async def _finish(self, result: GenerationResult) -> None:
        with anyio.CancelScope(shield=True):
            async with self._condition:
                self._result = result
                self._session = None
                self._task = None
                self._condition.notify_all()
        self._close_if_ready()

    def _close_if_ready(self) -> None:
        if self._result is not None and self._subscribers == 0:
            callback = self._on_closed
            self._on_closed = None
            if callback is not None:
                callback()


class GenerationJobs:
    def __init__(self) -> None:
        self._jobs: WeakKeyDictionary[ChatSession, GenerationJob] = WeakKeyDictionary()
        self._reserved: WeakKeyDictionary[ChatSession, bool] = WeakKeyDictionary()
        self._terminal: dict[str, GenerationResult] = {}

    def active(self, session: ChatSession) -> bool:
        current = self._jobs.get(session)
        return session in self._reserved or (current is not None and current.running)

    def reserve(self, session: ChatSession) -> bool:
        if self.active(session):
            return False
        self._reserved[session] = False
        return True

    def release(self, session: ChatSession) -> None:
        self._reserved.pop(session, None)

    def get(self, session: ChatSession) -> GenerationJob | None:
        return self._jobs.get(session)

    def take_terminal(self, session_id: str) -> GenerationResult | None:
        return self._terminal.pop(session_id, None)

    def terminal(self, session_id: str) -> GenerationResult | None:
        return self._terminal.get(session_id)

    def cancel(self, session: ChatSession) -> None:
        job = self._jobs.get(session)
        if job is not None:
            job.cancel()
        elif session in self._reserved:
            self._reserved[session] = True

    def clear(self, session_id: str, session: ChatSession | None = None) -> None:
        self._terminal.pop(session_id, None)
        if session is not None:
            job = self._jobs.pop(session, None)
            self._reserved.pop(session, None)
            if job is not None:
                job.cancel()

    def clear_all(self) -> None:
        self._terminal.clear()
        jobs = tuple(self._jobs.values())
        self._jobs.clear()
        self._reserved.clear()
        for job in jobs:
            job.cancel()

    def start(
        self,
        session: ChatSession,
        request: GenerationRequest,
        session_id: str | None = None,
    ) -> GenerationJob | None:
        current = self._jobs.get(session)
        if current is not None and (current.running or session in self._reserved):
            return None
        cancel_requested = self._reserved.get(session, False)
        self._reserved[session] = cancel_requested
        job = GenerationJob(session, request)
        self._jobs[session] = job
        session_ref = ref(session)
        job.on_closed(lambda: self._release(session_ref, session_id, job))
        session._task = job
        if cancel_requested:
            job.cancel()
        job.start()
        return job

    def _release(
        self,
        session_ref: ReferenceType[ChatSession],
        session_id: str | None,
        job: GenerationJob,
    ) -> None:
        session = session_ref()
        if session is not None and self._jobs.get(session) is job:
            self._jobs.pop(session)
            self._reserved.pop(session, None)
            if session_id is not None and job.result is not None:
                self._terminal[session_id] = job.result


generation_jobs = GenerationJobs()
