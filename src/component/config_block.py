import json
import os
import streamlit as st
from src.session import Session
from src.base import models
from src.mod import load_mods
from src.component import Component


class ConfigBlock(Component):

    def _load_data(self, file_path: str = "data.json") -> dict:
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_data(self, data: dict, file_path: str = "data.json") -> None:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def render_platform_selector(
        self, platforms: dict, platform_names: list[str], data: dict
    ) -> tuple[str | None, str | None]:
        col_platform, col_model = self.columns(2)

        with col_platform:
            self.write("**Platform**")
            saved_platform = data.get("selected_platform", None)
            if saved_platform and saved_platform in platform_names:
                current_platform = saved_platform
            else:
                current_platform = platform_names[0] if platform_names else None
            selected_platform_name = self.selectbox(
                label="Platform",
                options=platform_names,
                index=platform_names.index(current_platform) if current_platform else 0,
                key="platform_selectbox",
                disabled=(not platform_names),
                label_visibility="collapsed",
            )
            data["selected_platform"] = selected_platform_name

        with col_model:
            self.write("**Model**")
            platform_config = (
                platforms[selected_platform_name] if selected_platform_name else {}
            )
            platform_models = platform_config.get("models", [])
            if platform_models:
                saved_model = data.get("selected_model", None)
                if saved_model and saved_model in platform_models:
                    model_index = platform_models.index(saved_model)
                else:
                    model_index = 0
                selected_model = self.selectbox(
                    label="Model",
                    options=platform_models,
                    index=model_index,
                    key="model_selectbox",
                    label_visibility="collapsed",
                )
                data["selected_model"] = selected_model
            else:
                self.warning("No models available")
                selected_model = None

        return selected_platform_name, selected_model

    def render_management_panel(
        self,
        platforms: dict,
        platform_names: list[str],
        selected_platform_name: str | None,
        data: dict,
    ) -> None:
        with self.expander("**Management**", expanded=False):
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
                        "Channel", options=models.CHANNELS, key="new_channel"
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
                        self._save_data(data)
                        self.toast(f"Platform '{new_platform_name}' added", icon="✅")
                        st.rerun()
                    else:
                        self.error("Invalid name or platform already exists")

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
                            self._save_data(data)
                            self.toast(
                                f"Platform '{delete_platform}' deleted", icon="✅"
                            )
                            st.rerun()
                else:
                    self.warning("No platforms to delete")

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
                            self._save_data(data)
                            self.toast(f"Model '{new_model}' added", icon="✅")
                            st.rerun()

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
                                self._save_data(data)
                                self.toast(f"Model '{delete_model}' removed", icon="✅")
                                st.rerun()
                    else:
                        self.info("No models to remove")

            elif management_action == "Manage API Key" and selected_platform_name:
                platform_config = platforms[selected_platform_name]
                current_channel = platform_config.get("channel", "openai")
                channel_index = (
                    models.CHANNELS.index(current_channel)
                    if current_channel in models.CHANNELS
                    else 0
                )
                channel = st.selectbox(
                    "Channel",
                    options=models.CHANNELS,
                    index=channel_index,
                    key="channel_input",
                )
                st.write("**API Credentials**")
                api_key_value = platform_config.get("api_key", "")
                api_key = st.text_input(
                    "API Key",
                    value=api_key_value,
                    type="password",
                    key="api_key_input",
                )
                st.write("**Base URL** (Optional)")
                base_url = st.text_input(
                    "Base URL",
                    value=platform_config.get("base_url", ""),
                    key="base_url_input",
                )
                if channel == "gemini" and not base_url:
                    st.caption(
                        "Gemini 默认使用 "
                        "https://generativelanguage.googleapis.com/v1beta"
                    )

                if st.button(
                    "Save Credentials",
                    key="save_creds_btn",
                    type="primary",
                    use_container_width=True,
                ):
                    platform_config["channel"] = channel
                    platform_config["api_key"] = api_key
                    platform_config["base_url"] = base_url
                    data["platforms"][selected_platform_name] = platform_config
                    self._save_data(data)
                    st.toast("Credentials saved", icon="✅")
                    st.rerun()

    def render_preset_and_mods(self, data: dict) -> tuple[str, list[str], bool, bool, bool]:
        preset_text_input = self.empty()
        streaming_toggle = self.empty()
        thinking_toggle = self.empty()
        dice_toggle = self.empty()

        data["preset_text"] = preset_text_input.text_area(
            label="Enter your preset text:",
            value=data.get("preset_text", ""),
            height=400,
        )

        available_mods = load_mods("mods")
        mod_names = list(available_mods.keys())
        if mod_names:
            saved_mods = data.get("selected_mods", [])
            default_mods = [m for m in saved_mods if m in mod_names]
            selected_mods = self.multiselect(
                "Select mods",
                options=mod_names,
                default=default_mods,
                key="mod_select",
                placeholder="No mods selected",
            )
            data["selected_mods"] = selected_mods
        else:
            selected_mods = []
            self.info("No mods available")

        data["streaming_enabled"] = streaming_toggle.checkbox(
            label="启用流式输出",
            value=data.get("streaming_enabled", True),
        )

        data["thinking_enabled"] = thinking_toggle.checkbox(
            label="启用思考模式",
            value=data.get("thinking_enabled", False),
        )

        data["dice_enabled"] = dice_toggle.checkbox(
            label="启用跑团骰子 (Function Calling)",
            value=data.get("dice_enabled", False),
        )

        return (
            data.get("preset_text", ""),
            selected_mods,
            data.get("streaming_enabled", True),
            data.get("thinking_enabled", False),
            data.get("dice_enabled", False),
        )

    def create_session(
        self,
        api_key: str,
        model: str,
        base_url: str,
        streaming_enabled: bool = True,
        nickname: str = "Canti",
        channel: str = "openai",
    ) -> Session:
        bot = models.create_bot(
            channel=channel,
            api_key=api_key,
            model=model,
            base_url=base_url,
        )
        return Session(bot=bot, nickname=nickname, streaming_enabled=streaming_enabled)
