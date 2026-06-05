import typing
import time
import streamlit as st
from src.session import Session
from src.window import Window
from src.base import api, models
from src.mod import apply_mods
from src.component.chat_block import ChatBlock
from src.component.config_block import ConfigBlock
from src.component.model_switch_block import ModelSwitchBlock

CONTINUE_PROMPT = (
    "Please continue from where you left off. Do not repeat what you have already "
    "said, and ensure the flow remains consistent with the previous part."
)
IMAGE_FILE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}


def rerun_app():
    st.rerun()


def parse_chat_input(user_input: typing.Any) -> tuple[str, list[api.Attachment]]:
    if isinstance(user_input, str):
        return user_input, []

    prompt = getattr(user_input, "text", "") or ""
    files = getattr(user_input, "files", []) or []
    attachments: list[api.Attachment] = []
    for file in files:
        mime_type = getattr(file, "type", "") or "application/octet-stream"
        if mime_type not in IMAGE_FILE_TYPES:
            continue
        attachments.append(
            api.Attachment(
                filename=getattr(file, "name", "image"),
                mime_type=mime_type,
                data=file.getvalue(),
            )
        )
    return prompt, attachments


def init_session() -> Session:
    if "session" not in st.session_state:
        cfg = ConfigBlock()
        data = cfg._load_data()

        platforms = data.get("platforms", {})
        platform_names = list(platforms.keys())

        if not platform_names:
            st.warning("No platforms configured. Please add a platform to get started.")
            st.divider()
            st.write("**Add First Platform**")
            new_platform_name = st.text_input(
                "Platform Name", key="new_platform_name_initial"
            )
            new_channel = st.selectbox(
                "Channel", options=models.CHANNELS, key="new_channel_initial"
            )
            if st.button(
                "Add Platform", key="add_platform_btn_initial", type="primary"
            ):
                if new_platform_name:
                    platforms[new_platform_name] = {
                        "channel": new_channel,
                        "api_key": "",
                        "base_url": "",
                        "models": [],
                    }
                    data["platforms"] = platforms
                    cfg._save_data(data)
                    st.toast(f"Platform '{new_platform_name}' added", icon="✅")
                    st.rerun()
                else:
                    st.error("Please enter a platform name")
            return None

        selected_platform_name, selected_model = cfg.render_platform_selector(
            platforms, platform_names, data
        )
        cfg.render_management_panel(
            platforms, platform_names, selected_platform_name, data
        )
        preset_text, selected_mods, streaming_enabled, thinking_enabled = (
            cfg.render_preset_and_mods(data)
        )

        start_button = st.empty()

        if not start_button.button("Start", type="primary", key="start_btn"):
            return None
        start_button.empty()

        if not preset_text:
            st.error("Please enter preset text")
            return None

        preset_with_mods = apply_mods(
            preset_text, selected_mods if selected_mods else []
        )

        platform_config = platforms.get(selected_platform_name, {})
        api_key = platform_config.get("api_key", "")

        cfg._save_data(data)

        if not api_key:
            st.error("API Key is required")
            return None
        if not selected_model:
            st.error("Please select a model")
            return None

        bot = models.create_bot(
            channel=platform_config.get("channel", "openai"),
            api_key=api_key,
            model=selected_model,
            base_url=platform_config.get("base_url", ""),
            thinking_enabled=thinking_enabled,
        )
        session = Session(
            bot=bot,
            nickname="Canti",
            streaming_enabled=streaming_enabled,
        )
        st.session_state["session"] = session
        st.session_state["streaming_enabled"] = streaming_enabled
        st.session_state["runtime_platform"] = selected_platform_name
        st.session_state["runtime_model"] = selected_model
        st.session_state["runtime_thinking_enabled"] = thinking_enabled
        st.session_state["runtime_streaming_enabled"] = streaming_enabled

        for i in typing.cast(Session, st.session_state["session"]).process_preset(
            preset_with_mods
        ):
            st.toast(i if i else "None")

        cfg._save_data(data)

        st.rerun()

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
        case ["/ctn"]:
            if not session.history or session.history[-1].role != api.Message.Role.ASSISTANT:
                return "No assistant message to continue."
            st.session_state["prompt"] = CONTINUE_PROMPT
            st.session_state["continue_last_assistant"] = True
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
    if not st.session_state.get("continue_last_assistant"):
        st.session_state["continue_last_assistant"] = False
    if not st.session_state.get("prompt_attachments"):
        st.session_state["prompt_attachments"] = []


def show_sidebar(session: Session) -> None:
    with st.sidebar.container():
        ModelSwitchBlock().render(session)
        st.divider()
        for message in session.preset:
            ChatBlock().render(message.role.value, message.content)


def chat_container(session: Session) -> None:
    window = Window()
    continue_last_assistant = bool(st.session_state.get("continue_last_assistant"))
    continuing_message = (
        session.history[-1]
        if continue_last_assistant
        and session.history
        and session.history[-1].role == api.Message.Role.ASSISTANT
        else None
    )
    window.show_history(
        history=session.history[:-1] if continuing_message is not None else session.history
    )

    user_input = window.show_chat_input()

    if st.session_state.get("debug_info"):
        window.show_debug_info(st.session_state["debug_info"])
        st.session_state["debug_info"] = ""

    if st.session_state.get("running"):
        time.sleep(0.2)
        st.session_state["running"] = False
        rerun_app()

    if user_input:
        prompt, attachments = parse_chat_input(user_input)
        if prompt.startswith("/") and not attachments:
            st.session_state["debug_info"] = process_command(
                session=session, command=prompt
            )
            rerun_app()
        elif prompt or attachments:
            st.session_state["prompt"] = prompt
            st.session_state["prompt_attachments"] = attachments
            rerun_app()

    if not user_input and (
        st.session_state.get("prompt") or st.session_state.get("prompt_attachments")
    ):
        prompt: str = st.session_state["prompt"]
        attachments = list(st.session_state.get("prompt_attachments", []))
        st.session_state["prompt"] = ""
        st.session_state["prompt_attachments"] = []
        append_to_last_assistant = continuing_message is not None
        st.session_state["continue_last_assistant"] = False
        if append_to_last_assistant:
            window.ai_message_stream_text.set_text(
                continuing_message.content,
                render=True,
            )
        else:
            window.user_message.render(
                api.Message.Role.USER.value,
                prompt,
                attachments,
            )
        st.session_state["running"] = True
        try:
            window.ai_message_stream_text.write_append(
                session.chat(
                    prompt=prompt,
                    attachments=attachments,
                    append_to_last_assistant=append_to_last_assistant,
                )
            )
        finally:
            st.session_state["running"] = False


def main():
    init_state()
    session = init_session()
    if not session:
        return
    show_sidebar(session)
    chat_container(session)


if __name__ == "__main__":
    main()
