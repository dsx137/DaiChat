import typing
import time
import re
import streamlit as st
from .misc import util, smooth
from src.base import api
from src.stream_text import StreamText
from src.component.chat_block import process_chat_block


class Window:
    def __init__(self):
        self.history = st.empty()
        self.user_message = st.empty()
        self.ai_message = st.empty()
        self.debug_info = st.empty()
        self.chat_input = st.empty()

        self.ai_message_stream_text = StreamText(
            writer=lambda x: process_chat_block(
                self.ai_message, f"{api.Message.Role.ASSISTANT.value}:", x
            ),
        )

        self.debug_info_stream_text = StreamText(
            writer=lambda x: self.debug_info.info(x),
        )

    def show_sidebar(self, preset: typing.Iterable[api.Message]):
        with st.sidebar.container():
            for message in preset:
                process_chat_block(
                    st.empty(), f"{message.role.value}:", message.content
                )

    def show_history(self, history: typing.Iterable[api.Message]):
        with self.history.container():
            for message in history:
                process_chat_block(
                    st.empty(), f"{message.role.value}:", message.content
                )

    def show_debug_info(self, info: str):
        self.debug_info_stream_text.write_append(smooth.smooth_generate(iter(info)))
