import sys
import logging
import datetime
import typing
import re
import streamlit as st
from .base.api import Attachment, Message, Bot, Tool
from .misc import util, smooth
from .misc.retry import DEFAULT_MAX_RETRIES, DEFAULT_RETRY_DELAY, RetryContext, retry
from streamlit.delta_generator import DeltaGenerator

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())

PRESET_SECTION_RE = re.compile(
    r"(?m)(^|\n\n)(system|user|user_send|nickname)\s*:",
)


class Session:

    def __init__(
        self,
        bot: Bot,
        nickname: str,
        system: str = "",
        preset: typing.List[Message] = None,
        history: typing.List[Message] = None,
        history_max_len: int = 10,
        user_send: str = "{prompt}",
        streaming_enabled: bool = True,
        stream_max_retries: int = DEFAULT_MAX_RETRIES,
        stream_retry_delay: float = DEFAULT_RETRY_DELAY,
        tools: typing.List[Tool] = None,
        **_: typing.Any,
    ) -> None:
        self.bot = bot
        self.nickname = nickname
        self.system = system
        if not preset:
            preset = []
        self.preset = preset
        if not history:
            history = []
        self.history = history
        self.history_max_len = history_max_len
        self.user_send = user_send
        self.streaming_enabled = streaming_enabled
        self.stream_max_retries = max(stream_max_retries, 0)
        self.stream_retry_delay = max(stream_retry_delay, 0.0)
        self.tools: typing.List[Tool] = list(tools or [])

    def trim_history(self) -> None:
        while self.history_max_len and len(self.history) > self.history_max_len * 2:
            self.history = self.history[2:]

    def set_bot(self, bot: Bot) -> None:
        self.bot = bot

    def send_message(
        self,
        message: str,
        attachments: typing.Iterable[Attachment] = None,
    ) -> typing.Generator[str, None, None]:
        def start_stream() -> typing.Tuple[str, typing.Iterator[str]]:
            stream = self.bot.stream(
                message=message,
                history=util.strip_context(self.preset + self.history),
                system=self.system,
                attachments=attachments,
                tools=self.tools or None,
            )
            try:
                first_chunk = next(stream)
            except StopIteration:
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                raise RuntimeError("Empty response from stream")
            except Exception:
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                raise
            return first_chunk, stream

        first_chunk, stream = retry(
            start_stream,
            max_retries=self.stream_max_retries,
            retry_delay=self.stream_retry_delay,
            on_retry=lambda ctx: self._handle_retry_notification("stream", ctx),
        )

        try:
            yield first_chunk
            for chunk in stream:
                yield chunk
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def chat_with_retry(
        self,
        message: str,
        attachments: typing.Iterable[Attachment] = None,
    ) -> Message:
        def attempt() -> Message:
            reply = self.bot.chat(
                message=message,
                history=util.strip_context(self.preset + self.history),
                system=self.system,
                attachments=attachments,
                tools=self.tools or None,
            )
            if not reply or not reply.content:
                raise RuntimeError("Empty response from chat")
            return reply

        return retry(
            attempt,
            max_retries=self.stream_max_retries,
            retry_delay=self.stream_retry_delay,
            on_retry=lambda ctx: self._handle_retry_notification("chat", ctx),
        )

    def _handle_retry_notification(self, mode: str, context: RetryContext) -> None:
        prefix = "LLM 流式输出异常" if mode == "stream" else "LLM 同步输出异常"
        toast_text = (
            f"{prefix}（第 {context.attempt} 次尝试失败）："
            f"{str(context.exception) or '未知错误'}。"
            f"准备第 {context.next_attempt} 次重试（剩余 {context.remaining} 次，延迟 {context.backoff:.1f}s）。"
        )
        try:
            st.toast(toast_text)
        except Exception:
            logger.warning(toast_text)

    def process_preset(self, preset_text: str) -> typing.Generator[str, None, None]:
        try:
            self.preset = []

            sections = list(PRESET_SECTION_RE.finditer(preset_text))
            for index, section in enumerate(sections):
                yield f"Processing paragraph {index + 1}/{len(sections)}..."
                key = section.group(2)
                content_start = section.end()
                content_end = (
                    sections[index + 1].start()
                    if index + 1 < len(sections)
                    else len(preset_text)
                )
                content = preset_text[content_start:content_end].strip()

                match key:
                    case "system":
                        self.system = content
                    case "user":
                        # message = content
                        # reply = self.bot.chat(
                        #     message=message,
                        #     history=self.history,
                        #     system=self.system,
                        # )
                        # yield reply
                        # self.preset.append(Message(Message.Role.USER, message))
                        # self.preset.append(reply)
                        self.preset.append(Message(Message.Role.USER, content))
                    case "assistant":
                        self.preset.append(Message(Message.Role.ASSISTANT, content))
                    case "user_send":
                        self.user_send = content
                    case "nickname":
                        self.nickname = content
            yield "Preset loaded."
        except GeneratorExit:
            pass

    def join_user_send(self, prompt: str) -> str:
        return util.replace_placeholder(
            self.user_send,
            {
                "prompt": prompt,
                "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "nickname": self.nickname,
            },
        )

    def chat(
        self,
        prompt: str,
        attachments: typing.Iterable[Attachment] = None,
        append_to_last_assistant: bool = False,
    ) -> typing.Iterator[str]:
        reply = ""
        attachments = list(attachments or [])
        assistant_message: typing.Optional[Message] = None
        last_assistant_target = bool(
            append_to_last_assistant
            and self.history
            and self.history[-1].role == Message.Role.ASSISTANT
        )
        streamed_to_last_assistant = False
        try:
            if self.streaming_enabled:
                for c in smooth.smooth_generate(
                    smooth.prefetch_stream(
                        self.send_message(
                            message=self.join_user_send(prompt),
                            attachments=attachments,
                        )
                    )
                ):
                    if last_assistant_target:
                        self.history[-1].content += c
                        streamed_to_last_assistant = True
                    reply += c
                    yield c
                if not last_assistant_target:
                    assistant_message = Message(Message.Role.ASSISTANT, reply)
            else:
                reply_message = self.chat_with_retry(
                    message=self.join_user_send(prompt),
                    attachments=attachments,
                )
                reply = reply_message.content if reply_message else ""
                assistant_message = reply_message
                yield reply
        except GeneratorExit:
            if not last_assistant_target:
                reply += "\n****The conversation is interrupted by the user****"
        reply_content = assistant_message.content if assistant_message is not None else reply
        if last_assistant_target:
            if not streamed_to_last_assistant:
                self.history[-1].content += reply_content
        else:
            self.history.append(Message(Message.Role.USER, prompt, attachments))
            self.history.append(
                assistant_message
                if assistant_message is not None
                else Message(Message.Role.ASSISTANT, reply)
            )
        self.trim_history()

    def chat_callback(self, message: str, show: typing.Callable[[str], None]) -> None:
        for i in self.chat(message=message):
            show(i)
