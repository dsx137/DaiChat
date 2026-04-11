import re
import streamlit as st
from src.component import Component


class ChatBlock(Component):
    def __init__(self):
        self._dg = st.empty()

    def render(self, name: str, text: str) -> None:
        with self.chat_message(name):
            match = re.search(
                r"^<thinking>([\s\S]*?)</thinking>([\s\S]*)",
                text,
                re.DOTALL,
            )
            if match:
                thinking_content = match.group(1).strip()
                body_content = text[match.end() :].lstrip()
            else:
                thinking_content = ""
                body_content = text

            if thinking_content:
                with st.expander(f"🤔 Thinking..."):
                    st.write(thinking_content)
            if body_content:
                st.markdown(body_content, unsafe_allow_html=True)
