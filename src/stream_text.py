import streamlit as st
import typing
from streamlit.delta_generator import DeltaGenerator


class StreamText:

    def __init__(
        self,
        writer: typing.Callable[[str], None],
    ):
        self.text = ""
        self.write_provider = writer

    def set_text(self, text: str, render: bool = False) -> None:
        self.text = text
        if render:
            self.write_provider(self.text)

    def write(self, text: str) -> None:
        self.text += text
        self.write_provider(self.text)

    def write_append(self, iter: typing.Iterable[str]) -> None:
        for text in iter:
            self.write(text)
