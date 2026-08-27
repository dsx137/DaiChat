from __future__ import annotations

import unittest
from types import TracebackType
from typing import TypeAlias
from unittest.mock import patch

import anyio

from src.core.chat import StreamEvent
from src.ui.chat import MessageBlock, render_events

StepValue: TypeAlias = str | bool


class _FakeMessage:
    def __init__(self) -> None:
        self.tokens: list[str] = []
        self.sent = 0

    async def send(self) -> None:
        self.sent += 1

    async def stream_token(self, content: str) -> None:
        self.tokens.append(content)

    async def remove(self) -> None:
        return None


class _FakeStep:
    created: list[_FakeStep] = []

    def __init__(self, **kwargs: StepValue) -> None:
        self.kwargs = kwargs
        self.tokens: list[str] = []
        self.closed = False
        self.created.append(self)

    async def __aenter__(self) -> _FakeStep:
        return self

    async def __aexit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        self.closed = True

    async def stream_token(self, content: str) -> None:
        self.tokens.append(content)

    async def remove(self) -> None:
        return None


class ChainlitTraceTests(unittest.TestCase):
    def test_render_events_streams_each_trace_into_named_chainlit_step(self) -> None:
        async def events():
            yield StreamEvent.step_start("Assembler")
            yield StreamEvent.step_output(
                "Agent: Assembler\nInput:\nassembler-input\nFinal output:\nassembled"
            )
            yield StreamEvent.text("reply")
            yield StreamEvent.step_start("Scriber")
            yield StreamEvent.step_output(
                "Agent: Scriber\nInput:\nscriber-input\nFinal output:\nscribed"
            )

        async def run() -> None:
            _FakeStep.created = []
            message = _FakeMessage()
            block = MessageBlock(message, sent=False)
            with patch("src.ui.chat.cl.Step", _FakeStep):
                await render_events(events(), block)

            self.assertEqual([step.kwargs for step in _FakeStep.created], [
                {
                    "name": "Assembler",
                    "type": "tool",
                    "show_input": False,
                    "default_open": True,
                },
                {
                    "name": "Scriber",
                    "type": "tool",
                    "show_input": False,
                    "default_open": True,
                },
            ])
            self.assertEqual(
                [step.tokens for step in _FakeStep.created],
                [
                    [
                        "Agent: Assembler\nInput:\nassembler-input\nFinal output:\nassembled"
                    ],
                    ["Agent: Scriber\nInput:\nscriber-input\nFinal output:\nscribed"],
                ],
            )
            self.assertTrue(all(step.closed for step in _FakeStep.created))
            self.assertEqual(message.tokens, ["reply"])
            self.assertEqual(message.sent, 1)

        anyio.run(run)
