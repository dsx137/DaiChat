from __future__ import annotations

import re
from datetime import datetime
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final, Literal, Protocol

import anyio


MAX_TOOL_ROUNDS: Final = 8


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass(frozen=True, slots=True)
class Attachment:
    filename: str
    mime_type: str
    data: bytes

    @property
    def is_image(self) -> bool:
        return self.mime_type.startswith("image/")


@dataclass(slots=True)
class Message:
    role: Role
    content: str
    attachments: list[Attachment] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ToolResult:
    content: str
    notices: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, object]
    execute: Callable[[dict[str, object]], ToolResult]


@dataclass(frozen=True, slots=True)
class ChatRequest:
    message: str
    system: str
    history: list[Message]
    attachments: list[Attachment]
    tools: list[Tool]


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


class Provider(Protocol):
    async def events(self, request: ChatRequest, streaming: bool) -> AsyncIterator[StreamEvent]: ...

    async def aclose(self) -> None: ...


class ProviderError(Exception):
    pass


def error_message(error: BaseException) -> str:
    parts: list[str] = []
    current: BaseException | None = error
    while current is not None and len(parts) < 3:
        text = str(current).strip()
        if text and text not in parts:
            parts.append(text)
        current = current.__cause__ or current.__context__
    return "；".join(parts) or error.__class__.__name__


_HIDDEN = re.compile(r'<template\s+id\s*=\s*"hiddenContent-[^"]*"[^>]*>[\s\S]*?</template>')
_THINKING = re.compile(r"<thinking>[\s\S]*?(</thinking>|$)")
_PRESET = re.compile(r"(?m)(^|\n\n)(system|user|user_send|assistant|nickname)\s*:")
INTERRUPTED = "\n****The conversation is interrupted by the user****"


class ChatSession:
    def __init__(self, provider: Provider, nickname: str, streaming: bool, tools: list[Tool]) -> None:
        self.provider = provider
        self._default_nickname = nickname
        self.nickname = nickname
        self.streaming = streaming
        self.tools = tools
        self.system = ""
        self.preset: list[Message] = []
        self.history: list[Message] = []
        self.user_send = "{prompt}"
        self._scope: anyio.CancelScope | None = None


    def load_preset(self, text: str) -> None:
        self.nickname = self._default_nickname
        self.system = ""
        self.preset = []
        self.user_send = "{prompt}"
        sections = list(_PRESET.finditer(text))
        for index, section in enumerate(sections):
            end = sections[index + 1].start() if index + 1 < len(sections) else len(text)
            content = text[section.end() : end].strip()
            match section.group(2):
                case "system":
                    self.system = content
                case "user":
                    self.preset.append(Message(Role.USER, content))
                case "assistant":
                    self.preset.append(Message(Role.ASSISTANT, content))
                case "user_send":
                    self.user_send = content
                case "nickname":
                    self.nickname = content
                case unreachable:
                    raise AssertionError(f"Unknown preset section: {unreachable}")

    def set_nickname(self, nickname: str) -> None:
        if nickname.strip():
            self.nickname = nickname.strip()


    def cancel(self) -> None:
        if self._scope is not None:
            self._scope.cancel()


    async def replace_provider(self, provider: Provider) -> None:
        self.cancel()
        previous = self.provider
        await previous.aclose()
        self.provider = provider

    async def reconfigure(
        self,
        provider: Provider,
        streaming: bool,
        tools: list[Tool],
        preset: str,
    ) -> None:
        await self.replace_provider(provider)
        self.streaming = streaming
        self.tools = tools
        self.load_preset(preset)

    def clear_history(self) -> None:
        self.history.clear()

    def go_back(self) -> bool:
        if not self.history:
            return False
        boundary = self.history[:-1] if self.history[-1].role is Role.ASSISTANT else self.history
        index = next(
            (index for index in range(len(boundary) - 1, -1, -1) if boundary[index].role is Role.ASSISTANT),
            None,
        )
        self.truncate_history(index + 1 if index is not None else 0)
        return True

    def replace_reply(self, content: str) -> bool:
        if len(self.history) < 2:
            return False
        self.history[-1].content = content
        return True

    def truncate_history(self, length: int) -> None:
        del self.history[max(0, length) :]


    async def aclose(self) -> None:
        self.cancel()
        await self.provider.aclose()


    async def events(
        self,
        prompt: str,
        attachments: list[Attachment],
        continuing: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        continuing = continuing and bool(self.history) and self.history[-1].role is Role.ASSISTANT
        request_history = self._provider_history()
        if not continuing:
            self.history.append(Message(Role.USER, prompt, attachments))
            self._trim_history()
        reply = ""
        completed = False
        with anyio.CancelScope() as scope:
            self._scope = scope
            try:
                request = ChatRequest(self._apply_template(prompt), self.system, request_history, attachments, self.tools)
                async for event in self._with_retries(request):
                    if event.kind == "text":
                        reply += event.content
                    yield event
                completed = True
            except (GeneratorExit, anyio.get_cancelled_exc_class()):
                reply += INTERRUPTED
                raise
            finally:
                self._scope = None
                if completed or reply:
                    self._store_reply(reply, continuing)


    async def _with_retries(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        for attempt in range(4):
            produced = False
            try:
                async for event in self.provider.events(request, self.streaming):
                    produced = produced or event.kind in ("text", "thinking")
                    yield event
                return
            except ProviderError as error:
                if produced or attempt == 3:
                    raise
                delay = float(attempt + 1)
                mode = "流式" if self.streaming else "同步"
                yield StreamEvent.warning(
                    f"LLM {mode}输出异常（第 {attempt + 1} 次尝试失败）：{error}。"
                    f"准备第 {attempt + 2} 次重试（剩余 {3 - attempt} 次，延迟 {delay:.1f}s）。"
                )
                await anyio.sleep(delay)


    # Replace {prompt}, {date}, {nickname} placeholders in user_send before sending to provider.
    def _apply_template(self, prompt: str) -> str:
        return (
            self.user_send.replace("{prompt}", prompt)
            .replace("{date}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            .replace("{nickname}", self.nickname)
        )


    # Strip <thinking> and hidden <template> markup before sending history to the provider;
    # these tags are internal rendering hints, not part of the conversation content.
    def _provider_history(self) -> list[Message]:
        return [
            Message(
                message.role,
                _THINKING.sub("", _HIDDEN.sub("", message.content)).strip(),
                message.attachments,
            )
            for message in [*self.preset, *self.history]
        ]


    def _store_reply(self, reply: str, continuing: bool) -> None:
        if continuing:
            self.history[-1].content += reply
        else:
            self.history.append(Message(Role.ASSISTANT, reply))
        self._trim_history()


    def _trim_history(self) -> None:
        while len(self.history) > 200:
            self.history = self.history[2:]
