import re
import typing
import streamlit as st
from src.base.api import Attachment
from src.component import Component


class ChatBlock(Component):
    def __init__(self):
        self._dg = st.empty()

    def render(
        self,
        name: str,
        text: str,
        attachments: typing.Iterable[Attachment] = None,
    ) -> None:
        with self.chat_message(name):
            attachments = [attachment for attachment in attachments or [] if attachment.is_image]
            if attachments:
                columns = st.columns(min(len(attachments), 3))
                for index, attachment in enumerate(attachments):
                    with columns[index % len(columns)]:
                        st.image(
                            attachment.data,
                            caption=attachment.filename,
                            use_container_width=True,
                        )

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
