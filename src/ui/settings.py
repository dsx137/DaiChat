from __future__ import annotations

from collections.abc import Mapping

from chainlit.input_widget import (
    Checkbox,
    MultiSelect,
    Select,
    Switch,
    Tab,
    Tags,
    TextInput,
)

from src.infrastructure.config import (
    AppConfig,
    PlatformSettings,
    SessionSettings,
    load_mods,
)


class PresetTextInput(TextInput):
    def to_dict(self):
        data = super().to_dict()
        data["rows"] = 10
        data["style"] = {"fieldSizing": "content"}
        return data


def platform_choices(config: AppConfig) -> list[str]:
    return list(config.platforms)


def model_choices(config: AppConfig, platform: str | None) -> list[str]:
    selected = config.platforms.get(platform) if platform else None
    return list(selected.models) if selected else []


def resolve_model(
    config: AppConfig, platform: str | None, model: str | None
) -> tuple[str, str] | None:
    if platform not in config.platforms:
        return None
    if model not in config.platforms[platform].models:
        return None
    return platform, model


def first_model(config: AppConfig) -> tuple[str, str] | None:
    for name, platform in config.platforms.items():
        if platform.models:
            return name, platform.models[0]
    return None


def settings_tabs(
    config: AppConfig,
    values: Mapping[str, object] | None = None,
    *,
    reset_platform: bool = False,
) -> list[Tab]:
    chat = SessionSettings.model_validate(values or _chat_defaults(config))
    platform = PlatformSettings.model_validate(
        values or _platform_defaults(config, "add" if not config.platforms else "edit")
    )
    if reset_platform:
        platform = PlatformSettings.model_validate(
            {
                **platform.model_dump(by_alias=True),
                **_platform_defaults(config, platform.action, platform.platform),
            }
        )

    platforms = platform_choices(config)
    platform_name = (
        chat.platform if chat.platform in platforms else (platforms[0] if platforms else "")
    )
    models = model_choices(config, platform_name)
    model = chat.model if chat.model in models else (models[0] if models else "")
    mods = load_mods()
    chat_inputs = []
    if platforms:
        chat_inputs.append(
            Select(id="platform", label="平台", values=platforms, initial_value=platform_name)
        )
    if models:
        chat_inputs.append(
            Select(id="model", label="模型", values=models, initial_value=model)
        )
    if mods:
        chat_inputs.append(
            MultiSelect(
                id="mods",
                label="Mods",
                values=list(mods),
                initial=[name for name in chat.mods if name in mods],
            )
        )
    chat_inputs.extend(
        [
            TextInput(id="nickname", label="昵称", initial=chat.nickname),
            Switch(id="streaming", label="流式输出", initial=chat.streaming),
            Switch(id="thinking", label="思考模式", initial=chat.thinking),
            Switch(id="dice", label="跑团骰子 (Function Calling)", initial=chat.dice),
            PresetTextInput(
                id="preset", label="预设文本", multiline=True, initial=chat.preset
            ),
        ]
    )
    tabs = [
        Tab(
            id="chat",
            label="聊天",
            inputs=chat_inputs,
        ),
        Tab(id="platform", label="平台管理", inputs=_platform_inputs(config, platform)),
    ]
    return tabs


def _platform_inputs(config: AppConfig, settings: PlatformSettings) -> list:
    names = list(config.platforms)
    inputs: list = [
        Select(
            id="admin_action",
            label="操作",
            items={"编辑平台": "edit", "添加平台": "add", "删除平台": "delete"},
            initial_value=settings.action,
        )
    ]
    if settings.action == "add":
        inputs.extend(
            [
                TextInput(id="admin_name", label="新平台名称", initial=settings.name),
                Select(
                    id="admin_channel",
                    label="通道",
                    values=["openai", "gemini", "claude"],
                    initial_value=settings.channel,
                ),
                Tags(id="admin_models", label="模型", initial=settings.models),
                TextInput(
                    id="admin_base_url", label="Base URL", initial=settings.base_url
                ),
                TextInput(
                    id="admin_api_key",
                    label="API Key",
                    placeholder="留空则不设置",
                ),
            ]
        )
        return inputs

    inputs.append(
        Select(
            id="admin_platform",
            label="平台",
            values=names,
            initial_value=settings.platform or (names[0] if names else ""),
        )
    )
    if settings.action == "delete":
        inputs.append(
            Checkbox(
                id="admin_confirm_delete",
                label="确认删除该平台",
                initial=settings.confirm_delete,
            )
        )
        return inputs

    inputs.extend(
        [
            Select(
                id="admin_channel",
                label="通道",
                values=["openai", "gemini", "claude"],
                initial_value=settings.channel,
            ),
            Tags(id="admin_models", label="模型", initial=settings.models),
            TextInput(id="admin_base_url", label="Base URL", initial=settings.base_url),
            TextInput(
                id="admin_api_key",
                label="API Key",
                placeholder="留空则保持原样",
            ),
        ]
    )
    return inputs


def _chat_defaults(config: AppConfig) -> dict[str, object]:
    return {
        "platform": config.model.platform,
        "model": config.model.model,
        "nickname": config.preset.nickname,
        "mods": config.preset.mods,
        "streaming": config.model.streaming,
        "thinking": config.model.thinking,
        "dice": config.model.dice,
        "preset": config.preset.text,
    }


def _platform_defaults(
    config: AppConfig,
    action: str = "edit",
    name: str | None = None,
) -> dict[str, object]:
    if action == "add":
        return {
            "admin_action": action,
            "admin_platform": None,
            "admin_name": "",
            "admin_channel": "openai",
            "admin_models": [],
            "admin_base_url": "",
            "admin_api_key": "",
            "admin_confirm_delete": False,
        }
    selected = name if name in config.platforms else config.model.platform
    if selected not in config.platforms:
        selected = next(iter(config.platforms), None)
    platform = config.platforms.get(selected) if selected else None
    return {
        "admin_action": action,
        "admin_platform": selected,
        "admin_name": "",
        "admin_channel": platform.channel if platform else "openai",
        "admin_models": platform.models if platform else [],
        "admin_base_url": platform.base_url if platform else "",
        "admin_api_key": "",
        "admin_confirm_delete": False,
    }
