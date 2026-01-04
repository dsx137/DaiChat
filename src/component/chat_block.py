import re
import streamlit as st
from streamlit.delta_generator import DeltaGenerator


def process_chat_block(section: DeltaGenerator, name: str, text: str):
    with section.chat_message(name):
        match = re.search(r"^<think>(.*?)(?:</think>|$)", text, re.DOTALL)

        if match:
            thinking_content = match.group(1)
            body_content = re.sub(
                r"^<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL
            )
        else:
            thinking_content = ""
            body_content = text

        if thinking_content:
            with st.expander(f"🤔 Thinking..."):
                st.write(thinking_content)
        if body_content:
            st.markdown(body_content, unsafe_allow_html=True)
