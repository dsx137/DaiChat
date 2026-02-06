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
from src.mods import load_mods, apply_mods


def migrate_old_config(old_data: dict) -> dict:
    """将旧配置结构迁移到新结构"""
    old_channel = old_data.get("channel", "openai")
    new_data = {
        "platforms": {},
        "streaming_enabled": old_data.get("streaming_enabled", False),
        "preset_text": old_data.get("preset_text", ""),
    }
    channel_map = {
        "openai": "openai_default",
    }
    for old_key in ["openai"]:
        if old_key in old_data:
            platform_name = channel_map.get(old_key, f"{old_key}_custom")
            channel_value = old_key
            api_key = old_data[old_key].get("api_key", "")
            models_list = old_data[old_key].get("models", [])
            default_model = None
            if models_list:
                default_model = models_list[0]
            elif old_key == "openai":
                default_model = "gpt-4o"
            new_data["platforms"][platform_name] = {
                "channel": channel_value,
                "api_key": api_key,
                "base_url": "",
                "models": (
                    models_list
                    if models_list
                    else [default_model] if default_model else []
                ),
            }
    return new_data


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

        if "platforms" not in data:
            data = migrate_old_config(data)
            with open("data.json", "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)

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
                "Channel", options=["openai"], key="new_channel_initial"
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
                    with open("data.json", "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=4)
                    st.toast(f"Platform '{new_platform_name}' added", icon="✅")
                else:
                    st.error("Please enter a platform name")
            return None

        col_platform, col_model = st.columns(2)

        with col_platform:
            st.write("**Platform**")
            current_platform = st.session_state.get(
                "selected_platform", platform_names[0] if platform_names else None
            )
            if not platform_names or current_platform not in platform_names:
                current_platform = platform_names[0] if platform_names else None
            selected_platform_name = st.selectbox(
                label="Platform",
                options=platform_names,
                index=platform_names.index(current_platform) if current_platform else 0,
                key="platform_selectbox",
                disabled=(not platform_names),
                label_visibility="collapsed",
            )
            st.session_state["selected_platform"] = selected_platform_name

        with col_model:
            st.write("**Model**")
            platform_config = (
                platforms[selected_platform_name] if selected_platform_name else {}
            )
            platform_models = platform_config.get("models", [])
            if platform_models:
                selected_model = st.selectbox(
                    label="Model",
                    options=platform_models,
                    key="model_selectbox",
                    label_visibility="collapsed",
                )
            else:
                st.warning("No models available")
                selected_model = None

        with st.expander("**Management**", expanded=False):
            management_action = st.selectbox(
                "Select Action",
                options=[
                    "Add Platform",
                    "Delete Platform",
                    "Manage Models",
                    "Manage API Key",
                ],
                key="management_action",
            )

            if management_action == "Add Platform":
                col_name, col_channel = st.columns([2, 1])
                with col_name:
                    new_platform_name = st.text_input(
                        "New Platform Name", key="new_platform_name"
                    )
                with col_channel:
                    new_channel = st.selectbox(
                        "Channel", options=["openai"], key="new_channel"
                    )

                if st.button(
                    "Add",
                    key="add_platform_btn",
                    type="secondary",
                    use_container_width=True,
                ):
                    if new_platform_name and new_platform_name not in platforms:
                        platforms[new_platform_name] = {
                            "channel": new_channel,
                            "api_key": "",
                            "base_url": "",
                            "models": [],
                        }
                        data["platforms"] = platforms
                        with open("data.json", "w", encoding="utf-8") as f:
                            json.dump(data, f, ensure_ascii=False, indent=4)
                        st.toast(f"Platform '{new_platform_name}' added", icon="✅")
                    else:
                        st.error("Invalid name or platform already exists")

            elif management_action == "Delete Platform":
                if platform_names:
                    col_del_select = st.columns([2])
                    with col_del_select[0]:
                        delete_platform = st.selectbox(
                            "Select platform to delete",
                            options=platform_names,
                            key="delete_platform_select",
                        )

                    if st.button(
                        "Delete",
                        key="delete_platform_btn",
                        type="primary",
                        use_container_width=True,
                    ):
                        if delete_platform in platforms:
                            del platforms[delete_platform]
                            data["platforms"] = platforms
                            with open("data.json", "w", encoding="utf-8") as f:
                                json.dump(data, f, ensure_ascii=False, indent=4)
                            st.toast(f"Platform '{delete_platform}' deleted", icon="✅")
                else:
                    st.warning("No platforms to delete")

            elif management_action == "Manage Models" and selected_platform_name:
                platform_config = platforms[selected_platform_name]
                platform_models = platform_config.get("models", [])

                col_m1, col_m2 = st.columns(2)

                with col_m1:
                    st.write("**Add Model**")
                    new_model = st.text_input("Model name", key="new_model_input")
                    if st.button(
                        "Add Model", key="add_model_btn", use_container_width=True
                    ):
                        if new_model and new_model not in platform_models:
                            platform_models.append(new_model)
                            platform_config["models"] = platform_models
                            data["platforms"][selected_platform_name] = platform_config
                            with open("data.json", "w", encoding="utf-8") as f:
                                json.dump(data, f, ensure_ascii=False, indent=4)
                            st.toast(f"Model '{new_model}' added", icon="✅")

                with col_m2:
                    st.write("**Remove Model**")
                    if platform_models:
                        delete_model = st.selectbox(
                            "Select model to remove",
                            options=platform_models,
                            key="delete_model_select",
                        )
                        if st.button(
                            "Remove Model",
                            key="remove_model_btn",
                            type="primary",
                            use_container_width=True,
                        ):
                            if delete_model in platform_models:
                                platform_models.remove(delete_model)
                                platform_config["models"] = platform_models
                                data["platforms"][
                                    selected_platform_name
                                ] = platform_config
                                with open("data.json", "w", encoding="utf-8") as f:
                                    json.dump(data, f, ensure_ascii=False, indent=4)
                                st.toast(f"Model '{delete_model}' removed", icon="✅")
                    else:
                        st.info("No models to remove")

            elif management_action == "Manage API Key" and selected_platform_name:
                platform_config = platforms[selected_platform_name]
                st.write("**API Credentials**")
                api_key_value = platform_config.get("api_key", "")
                api_key = st.text_input(
                    "API Key", value=api_key_value, type="password", key="api_key_input"
                )
                st.write("**Base URL** (Optional)")
                base_url = st.text_input(
                    "Base URL",
                    value=platform_config.get("base_url", ""),
                    key="base_url_input",
                )

                if st.button(
                    "Save Credentials",
                    key="save_creds_btn",
                    type="primary",
                    use_container_width=True,
                ):
                    platform_config["api_key"] = api_key
                    platform_config["base_url"] = base_url
                    data["platforms"][selected_platform_name] = platform_config
                    with open("data.json", "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=4)
                    st.toast("Credentials saved", icon="✅")

        preset_text_input = st.empty()
        selected_mods = st.empty()
        streaming_toggle = st.empty()
        start_button = st.empty()

        data["preset_text"] = preset_text_input.text_area(
            label="Enter your preset text:",
            value=data.get("preset_text", ""),
            height=400,
        )

        # Mod selection
        available_mods = load_mods("mods")
        mod_names = list(available_mods.keys())
        if mod_names:
            selected_mods.multiselect(
                "Select mods",
                options=mod_names,
                key="mod_select",
                placeholder="No mods selected",
            )
            data["selected_mods"] = selected_mods
        else:
            data["selected_mods"] = []
            st.info("No mods available")

        data["streaming_enabled"] = streaming_toggle.checkbox(
            label="启用流式输出",
            value=data.get("streaming_enabled", True),
        )

        if not start_button.button("Start", type="primary", key="start_btn"):
            return None
        start_button.empty()

        if not data.get("preset_text"):
            st.error("Please enter preset text")
            return None

        preset_text_input.empty()

        # Apply mods to preset text
        preset_with_mods = apply_mods(
            data.get("preset_text", ""), data.get("selected_mods", [])
        )

        platform_config = platforms.get(selected_platform_name, {})
        channel = platform_config.get("channel", "openai")
        api_key = platform_config.get("api_key", "")
        base_url = platform_config.get("base_url", "")

        with open("data.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

        if not api_key:
            st.error("API Key is required")
            return None
        if not selected_model:
            st.error("Please select a model")
            return None

        if channel == "openai":
            bot = models.OpenAI(
                api_key=api_key, model=selected_model, base_url=base_url
            )
        else:
            bot = models.OpenAI(
                api_key=api_key, model=selected_model, base_url=base_url
            )

        st.session_state["session"] = Session(
            bot=bot,
            nickname="Canti",
            streaming_enabled=data.get("streaming_enabled", True),
        )
        st.session_state["streaming_enabled"] = data.get("streaming_enabled", True)

        preset_text_input.empty()
        for i in typing.cast(Session, st.session_state["session"]).process_preset(
            preset_with_mods
        ):
            st.toast(i if i else "None")

        with open("data.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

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
            process_chat_block(st.empty(), f"{message.role.value}:", message.content)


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
