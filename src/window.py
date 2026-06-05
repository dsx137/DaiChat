import typing
import time
import re
import streamlit as st
from .misc import util, smooth
from src.base import api
from src.stream_text import StreamText
from src.component.chat_block import ChatBlock


class Window:
    def __init__(self):
        self.history = st.empty()
        self.user_message = ChatBlock()
        self.ai_message = ChatBlock()
        self.debug_info = st.empty()
        self.chat_input = st.empty()

        self.ai_message_stream_text = StreamText(
            writer=lambda x: self.ai_message.render(api.Message.Role.ASSISTANT.value, x)
        )

        self.debug_info_stream_text = StreamText(
            writer=lambda x: self.debug_info.info(x),
        )

    def show_chat_input(self) -> typing.Any:
        return self.chat_input.chat_input(
            placeholder=f"{api.Message.Role.USER.value}:",
            accept_file="multiple",
            file_type=["png", "jpg", "jpeg", "webp", "gif"],
        )

    def show_sidebar(self, preset: typing.Iterable[api.Message]):
        with st.sidebar.container():
            for message in preset:
                ChatBlock().render(message.role.value, message.content)

    def show_history(self, history: typing.Iterable[api.Message]):
        with self.history.container():
            for message in history:
                ChatBlock().render(
                    message.role.value,
                    message.content,
                    message.attachments,
                )

    def show_debug_info(self, info: str):
        self.debug_info_stream_text.write_append(smooth.smooth_generate(iter(info)))
