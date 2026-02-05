import json
import os
import typing
import time
import streamlit as st
from streamlit.errors import StreamlitAPIException
from src.session import Session
from src.window import Window
from src.base import api
from src.base import models
from src.component.chat_block import process_chat_block


if hasattr(st, "fragment"):
    fragment = st.fragment
else:
    def fragment(func=None, **kwargs):
        if func is None:
            return lambda f: f
        return func


def rerun_fragment():
    try:
        st.rerun(scope="fragment")
    except (TypeError, StreamlitAPIException):
        st.rerun()


def init_session() -> Session:
    if "session" not in st.session_state:
        data = {}
        if os.path.exists("data.json"):
            with open("data.json", "r", encoding="utf-8") as f:
                data = json.load(f)

        api_key_input = st.empty()
        model_name_input = st.empty()
        preset_text_input = st.empty()
        streaming_toggle = st.empty()
        start_button = st.empty()

        data["api_key"] = api_key_input.text_input(
            label="Enter your api key:", value=data["api_key"]
        )
        data["model_name"] = model_name_input.text_input(
            label="Enter model name (default: gemini-3-pro-preview):",
            value=data.get("model_name", "gemini-3-pro-preview"),
        )
        data["preset_text"] = preset_text_input.text_area(
            label="Enter your preset text:", value=data["preset_text"], height=800
        )
        data["streaming_enabled"] = streaming_toggle.checkbox(
            label="启用流式输出",
            value=data.get("streaming_enabled", True),
        )

        if not start_button.button("Start"):
            return None
        start_button.empty()

        if not data.get("api_key") or not data.get("preset_text"):
            return None

        api_key_input.empty()
        model_name_input.empty()
        streaming_toggle.empty()
        bot = models.OpenAI(
            api_key=data["api_key"],
            model=data["model_name"],
        )
        st.session_state["session"] = Session(
            bot=bot,
            nickname="Canti",
            streaming_enabled=data.get("streaming_enabled", True),
        )
        st.session_state["streaming_enabled"] = data.get("streaming_enabled", True)

        preset_text_input.empty()
        for i in typing.cast(Session, st.session_state["session"]).process_preset(
            data["preset_text"]
        ):
            st.toast(i if i else "None")

        with open("data.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    session = typing.cast(Session, st.session_state["session"])
    if not hasattr(session, "streaming_enabled"):
        session.streaming_enabled = st.session_state.get("streaming_enabled", True)
    return session


def process_command(session: Session, command: str) -> str:
    match command.split():
        case ["/rege"]:
            if len(session.history) < 2:
                return "Chat history too short to regenerate."
            prompt = session.history[-2].content
            session.history = session.history[:-2]
            st.session_state["prompt"] = prompt
        case ["/nickname", *nickname]:
            session.nickname = " ".join(nickname)
            return f"Nickname changed to {session.nickname}."
        case ["/clear"]:
            session.history = []
            return "Chat history cleared."
        case ["/nmp"]:
            for message in session.preset:
                if message.role == api.Message.Role.ASSISTANT:
                    message.content = "get"
            return "Done."
        case ["/back"]:
            if len(session.history) < 2:
                return "Chat history too short to go back."
            else:
                session.history = session.history[:-2]
                return "Chat history back."
        case ["/reply", *content]:
            if len(session.history) < 2:
                return "Chat history too short."
            session.history[-1].content = " ".join(content)
            return "Reply changed."
        case ["/raw", *content]:
            st.session_state["prompt"] = " ".join(content)
        case _:
            return "Command not found."


def init_state():
    if not st.session_state.get("running"):
        st.session_state["running"] = False
    if not st.session_state.get("prompt"):
        st.session_state["prompt"] = ""
    if not st.session_state.get("debug_info"):
        st.session_state["debug_info"] = ""


def render_sidebar(preset: typing.Iterable[api.Message]) -> None:
    with st.sidebar.container():
        for message in preset:
            process_chat_block(
                st.empty(), f"{message.role.value}:", message.content
            )


@fragment
def chat_container(session: Session) -> None:
    window = Window()

    window.show_history(history=session.history)
    if st.session_state.get("debug_info"):
        window.show_debug_info(st.session_state["debug_info"])
        st.session_state["debug_info"] = ""

    user_input = window.chat_input.chat_input(
        placeholder=f"{api.Message.Role.USER.value}:"
    )
    if user_input:
        if user_input.startswith("/"):
            st.session_state["debug_info"] = process_command(
                session=session, command=user_input
            )
            rerun_fragment()
        else:
            st.session_state["prompt"] = user_input
            rerun_fragment()

    if st.session_state.get("running"):
        time.sleep(0.2)
        st.session_state["running"] = False
        rerun_fragment()

    if not user_input and st.session_state.get("prompt"):
        prompt: str = st.session_state["prompt"]
        st.session_state["prompt"] = ""
        window.user_message.chat_message(f"{api.Message.Role.USER.value}:").write(
            prompt
        )

        st.session_state["running"] = True
        try:
            window.ai_message_stream_text.write_append(session.chat(prompt=prompt))
        finally:
            st.session_state["running"] = False


def main():
    init_state()
    session = init_session()
    if not session:
        return

    render_sidebar(session.preset)
    chat_container(session)


if __name__ == "__main__":
    main()
