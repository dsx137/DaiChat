import sys
import logging
import datetime
import typing
import time
from .base.api import Message, Bot
from .misc import util, smooth
from streamlit.delta_generator import DeltaGenerator

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())


class Session:

    def __init__(
        self,
        bot: Bot,
        nickname: str,
        preamble: str = "",
        preset: typing.List[Message] = None,
        history: typing.List[Message] = None,
        history_max_len: int = 20,
        user_send: str = "{prompt}",
    ) -> None:
        self.bot = bot
        self.nickname = nickname
        self.preamble = preamble
        if not preset:
            preset = []
        self.preset = preset
        if not history:
            history = []
        self.history = history
        self.history_max_len = history_max_len
        self.user_send = user_send

    def trim_history(self) -> None:
        while self.history_max_len and len(self.history) > self.history_max_len * 2:
            self.history = self.history[2:]

    def send_message(
        self,
        message: str,
    ) -> typing.Generator[str, None, None]:
        yield from self.bot.stream(
            message=message, history=self.preset + self.history, preamble=self.preamble
        )

    def process_preset(self, preset_text: str) -> typing.Generator[str, None, None]:
        try:
            self.preset = []

            paragraphs = preset_text.split("\n\n")
            for index, paragraph in enumerate(paragraphs):
                yield f"Processing paragraph {index + 1}/{len(paragraphs)}..."
                match paragraph.split(":", 1):
                    case ["system", system]:
                        self.preamble = system.strip()
                    case ["user", user]:
                        message = user.strip()
                        reply = self.bot.chat(
                            message=message,
                            history=self.history,
                            preamble=self.preamble,
                        )
                        yield reply
                        self.preset.append(Message(Message.Role.USER, message))
                        self.preset.append(reply)
                    case ["user_send", user_send]:
                        self.user_send = user_send.strip()
                    case ["nickname", nickname]:
                        self.nickname = nickname.strip()
                    case _:
                        pass
            yield "Preset loaded."
        except GeneratorExit:
            pass

    def join_user_send(self, prompt: str) -> str:
        return self.user_send.format(
            prompt=prompt,
            date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            nickname=self.nickname,
        )

    def chat(self, prompt: str) -> typing.Iterator[str]:
        reply = ""
        try:
            raw_stream = self.send_message(message=self.join_user_send(prompt))
            prefetched_stream = smooth.prefetch_stream(raw_stream)
            for c in smooth.smooth_generate(prefetched_stream):
                yield c
                reply += c
        except GeneratorExit:
            reply += "\n****The conversation is interrupted by the user****"
        self.history.append(Message(Message.Role.USER, prompt))
        self.history.append(Message(Message.Role.ASSISTANT, reply))
        self.trim_history()

    def chat_callback(self, message: str, show: typing.Callable[[str], None]) -> None:
        for i in self.chat(message=message):
            show(i)


# T = typing.TypeVar("T")


# def retry(func: typing.Callable[[None], T]) -> T:
#     error_times = 0

#     while True:
#         res = func()
#         try:
#             if not res:
#                 raise Exception("No response received.")
#             return res
#         except Exception as e:
#             error_times += 1
#             if error_times >= 3:
#                 show("Error occurred too many times.")
#                 raise e
#             else:
#                 show(e)
#                 show("Error occurred. Retrying...")
