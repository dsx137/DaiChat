from __future__ import annotations

import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import anyio

from src.core.chat import Attachment, ChatSession, ProviderError, StreamEvent
from src.core.turns import TurnId
from src.infrastructure.config import AppConfig
from src.ui import generation, handlers
from src.ui.generation_jobs import GenerationJobs, GenerationRequest, GenerationResult


class SessionReconnectIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("src.ui.settings.FRONTEND_MODS_PATH", directory))

    def test_live_callback_consumes_terminal_result_by_session_id(self) -> None:
        class Session(ChatSession):
            def __init__(self) -> None:
                super().__init__("Tester", streaming=False)

            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                raise ProviderError("provider unavailable")
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            session = Session()
            jobs = GenerationJobs()
            job = jobs.start(
                session,
                GenerationRequest("prompt", (), False),
                "terminal-session",
            )
            assert job is not None
            await job.wait()
            user_session = MagicMock()
            values: dict[str, ChatSession | bool | GenerationResult | str | None] = {
                "session": session,
                "generation_active": True,
            }
            user_session.get.side_effect = lambda key, default=None: values.get(key, default)
            user_session.set.side_effect = values.__setitem__
            chat_settings = MagicMock()
            chat_settings.send = AsyncMock(return_value={})
            context = SimpleNamespace(
                session=SimpleNamespace(id="terminal-session", to_clear=False)
            )
            try:
                with (
                    patch.object(handlers, "context", context),
                    patch.object(handlers.cl, "user_session", user_session),
                    patch.object(handlers, "generation_jobs", jobs),
                    patch.object(generation, "generation_jobs", jobs),
                    patch.object(handlers, "load_config", return_value=AppConfig()),
                    patch.object(handlers, "save_session_settings"),
                    patch.object(handlers.cl, "ChatSettings", return_value=chat_settings),
                    patch.object(handlers.ui, "toast", AsyncMock()),
                ):
                    await handlers.start_chat()

                result = values.get("generation_result")
                self.assertIsInstance(result, GenerationResult)
                assert isinstance(result, GenerationResult)
                self.assertEqual(result.status, "failed")
                self.assertEqual(str(result.error), "provider unavailable")
                self.assertIsNone(jobs.take_terminal("terminal-session"))
            finally:
                await session.aclose()

        anyio.run(exercise)

    def test_disconnect_keeps_active_job_for_later_callback(self) -> None:
        class Session(ChatSession):
            def __init__(self) -> None:
                super().__init__("Tester", streaming=False)
                self.release = anyio.Event()
                self.calls = 0

            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                self.calls += 1
                await self.release.wait()
                yield StreamEvent.text("reply")

        async def exercise() -> None:
            session = Session()
            jobs = GenerationJobs()
            request = GenerationRequest("prompt", (), False)
            job = jobs.start(session, request, "reconnect-session")
            assert job is not None
            first_subscriber = job.subscribe()
            user_session = MagicMock()
            values: dict[str, ChatSession | bool | GenerationResult | str | None] = {
                "session": session,
                "session_id": "reconnect-session",
            }
            user_session.get.side_effect = lambda key, default=None: values.get(key, default)
            user_session.set.side_effect = values.__setitem__
            context = SimpleNamespace(
                session=SimpleNamespace(id="reconnect-session", to_clear=False)
            )
            try:
                chat_settings = MagicMock()
                chat_settings.send = AsyncMock(return_value={})
                with (
                    patch.object(handlers, "context", context),
                    patch.object(handlers.cl, "user_session", user_session),
                    patch.object(handlers, "generation_jobs", jobs),
                    patch.object(generation, "generation_jobs", jobs),
                    patch.object(handlers, "load_config", return_value=AppConfig()),
                    patch.object(handlers, "save_session_settings"),
                    patch.object(handlers.cl, "ChatSettings", return_value=chat_settings),
                    patch.object(handlers.ui, "toast", AsyncMock()),
                ):
                    await handlers.end_chat()
                    await first_subscriber.aclose()
                    self.assertIsNone(jobs.start(session, request))
                    session.release.set()
                    result = await job.wait()
                    await handlers.start_chat()

                self.assertEqual(session.calls, 1)
                self.assertEqual(result.status, "succeeded")
                self.assertFalse(values["generation_active"])
                callback_result = values.get("generation_result")
                self.assertIsInstance(callback_result, GenerationResult)
                assert isinstance(callback_result, GenerationResult)
                self.assertEqual(callback_result.status, "succeeded")
            finally:
                await session.aclose()

        anyio.run(exercise)

    def test_explicit_clear_cancels_retained_generation_job(self) -> None:
        class Session(ChatSession):
            def __init__(self) -> None:
                super().__init__("Tester", streaming=False)
                self.started = anyio.Event()

            async def events(
                self,
                prompt: str,
                attachments: list[Attachment],
                continuing: bool = False,
                replacement_turn_id: TurnId | None = None,
                continuation_turn_id: TurnId | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del prompt, attachments, continuing, replacement_turn_id, continuation_turn_id
                self.started.set()
                await anyio.sleep_forever()
                yield StreamEvent.text("unreachable")

        async def exercise() -> None:
            session = Session()
            jobs = GenerationJobs()
            job = jobs.start(
                session, GenerationRequest("prompt", (), False), "clear-session"
            )
            assert job is not None
            await session.started.wait()
            user_session = MagicMock()
            values: dict[str, ChatSession | None] = {"session": session}
            user_session.get.side_effect = lambda key, default=None: values.get(key, default)
            user_session.set.side_effect = values.__setitem__
            try:
                with (
                    patch.object(
                        handlers,
                        "context",
                        SimpleNamespace(
                            session=SimpleNamespace(id="clear-session", to_clear=True)
                        ),
                    ),
                    patch.object(handlers.cl, "user_session", user_session),
                    patch.object(handlers, "generation_jobs", jobs),
                ):
                    await handlers.end_chat()

                result = await job.wait()
                self.assertEqual(result.status, "cancelled")
                self.assertIsNone(jobs.take_terminal("clear-session"))
                self.assertIsNone(values["session"])
            finally:
                await session.aclose()

        anyio.run(exercise)
