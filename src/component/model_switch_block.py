import streamlit as st

from src.base import models
from src.component import Component
from src.component.config_block import ConfigBlock
from src.session import Session


class ModelSwitchBlock(Component):

    def __init__(self):
        super().__init__()
        self.config = ConfigBlock()

    def render(self, session: Session) -> None:
        current_model = st.session_state.get("runtime_model", "Unknown model")
        if self.button(f"切换模型：{current_model}", key="runtime_model_switch_btn"):
            self.render_dialog(session)

    @st.dialog("切换当前会话模型")
    def render_dialog(self, session: Session) -> None:
        data = self.config._load_data()
        platforms = data.get("platforms", {})
        platform_names = list(platforms.keys())
        if not platform_names:
            st.warning("No platforms configured")
            return

        current_platform = st.session_state.get("runtime_platform")
        if current_platform not in platform_names:
            current_platform = platform_names[0]

        selected_platform = st.selectbox(
            "Platform",
            options=platform_names,
            index=platform_names.index(current_platform),
            key="runtime_platform_selectbox",
        )
        platform_config = platforms.get(selected_platform, {})
        platform_models = platform_config.get("models", [])
        if not platform_models:
            st.warning("No models available")
            return

        current_model = st.session_state.get("runtime_model")
        if current_model not in platform_models:
            current_model = platform_models[0]

        selected_model = st.selectbox(
            "Model",
            options=platform_models,
            index=platform_models.index(current_model),
            key="runtime_model_selectbox",
        )
        thinking_enabled = st.checkbox(
            "启用思考模式",
            value=st.session_state.get(
                "runtime_thinking_enabled", data.get("thinking_enabled", False)
            ),
            key="runtime_thinking_enabled_checkbox",
        )
        streaming_enabled = st.checkbox(
            "启用流式输出",
            value=st.session_state.get(
                "runtime_streaming_enabled",
                getattr(
                    session,
                    "streaming_enabled",
                    data.get("streaming_enabled", True),
                ),
            ),
            key="runtime_streaming_enabled_checkbox",
        )

        if st.button("切换", type="primary", use_container_width=True):
            if not platform_config.get("api_key", ""):
                st.error("API Key is required")
                return
            session.set_bot(
                models.create_bot(
                    channel=platform_config.get("channel", "openai"),
                    api_key=platform_config.get("api_key", ""),
                    model=selected_model,
                    base_url=platform_config.get("base_url", ""),
                    thinking_enabled=thinking_enabled,
                )
            )
            session.streaming_enabled = streaming_enabled
            st.session_state["runtime_platform"] = selected_platform
            st.session_state["runtime_model"] = selected_model
            st.session_state["runtime_thinking_enabled"] = thinking_enabled
            st.session_state["runtime_streaming_enabled"] = streaming_enabled
            st.toast(f"当前会话模型已切换为 {selected_model}", icon="✅")
            st.rerun()
