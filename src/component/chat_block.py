import re
import streamlit as st
from src.component import Component


class ChatBlock(Component):
    def __init__(self):
        self._dg = st.empty()

    def render(self, name: str, text: str) -> None:
        with self.chat_message(name):
            thinking_content, body_content = self._split_thinking(text)

            if thinking_content:
                with st.expander("🤔 Thinking..."):
                    st.write(thinking_content)
            if body_content:
                st.markdown(body_content, unsafe_allow_html=True)

    def _split_thinking(self, text: str) -> tuple[str, str]:
        closed_match = re.search(
            r"^<thinking>([\s\S]*?)</thinking>([\s\S]*)",
            text,
            re.DOTALL,
        )
        if closed_match:
            return closed_match.group(1).strip(), closed_match.group(2).lstrip()

        open_match = re.search(r"^<thinking>([\s\S]*)", text, re.DOTALL)
        if open_match:
            return open_match.group(1).strip(), ""

        return "", text
